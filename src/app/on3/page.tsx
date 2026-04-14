"use client";

import { useEffect, useRef, useState } from "react";
import * as ort from "onnxruntime-web";
import { postprocess, drawBoxes, SegResult } from "@/app/on3/postprocess";

type Status =
  | "idle"
  | "model-loading"
  | "model-ready"
  | "running"
  | "done"
  | "error";

export default function ClientSeg() {
  const [status, setStatus] = useState<Status>("idle");
  const [logs, setLogs] = useState<string[]>([]);
  const [outputs, setOutputs] = useState<string[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [imgEl, setImgEl] = useState<HTMLImageElement | null>(null);

  const sessionRef = useRef<ort.InferenceSession | null>(null);

  // ---- load model once ----
  const loadModel = async () => {
    if (sessionRef.current) return;

    setStatus("model-loading");
    setLogs((l) => [...l, "Loading model..."]);

    const modelUrl = `${location.origin}/models/best-ds8-seg.onnx`;

    sessionRef.current = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["webgpu", "wasm"],
    //   wasmPaths: `${location.origin}/ort-wasm/`,
    });

    setStatus("model-ready");
    setLogs((l) => [...l, "Model ready"]);
  };

  useEffect(() => {
    loadModel();
  }, []);

  // ---- run inference ----
  const runInference = async () => {
    if (!file || !sessionRef.current) return;

    setLogs([]);
    setOutputs([]);
    setStatus("running");

    try {
      const img = new Image();
      img.src = URL.createObjectURL(file);
      await new Promise((res) => (img.onload = () => res(true)));
      setImgEl(img);

      // preprocess: resize + normalize to Float32Array (YOLOv8 expects [1,3,H,W])
      const canvas = document.createElement("canvas");
      canvas.width = 640;
      canvas.height = 640;
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const input = new Float32Array(1 * 3 * 640 * 640);

      for (let y = 0; y < 640; y++) {
        for (let x = 0; x < 640; x++) {
          const idx = (y * 640 + x) * 4;
          input[y * 640 + x] = imgData.data[idx] / 255; // R
          input[640 * 640 + y * 640 + x] = imgData.data[idx + 1] / 255; // G
          input[2 * 640 * 640 + y * 640 + x] = imgData.data[idx + 2] / 255; // B
        }
      }

      const t0 = performance.now();
      const feeds = { images: new ort.Tensor("float32", input, [1, 3, 640, 640]) };
      const results = await sessionRef.current.run(feeds);

      // postprocess → masks + boxes
      const segResults: SegResult[] = postprocess(results, img);

      // draw bounding boxes
      segResults.forEach((r) => drawBoxes(r.canvas, segResults));

      setOutputs(segResults.map((r) => r.canvas.toDataURL()));
      setStatus("done");
      setLogs((l) => [...l, `Done in ${(performance.now() - t0).toFixed(0)}ms`]);
    } catch (err: any) {
      setStatus("error");
      setLogs((l) => [...l, `✗ ${err?.message || "inference error"}`]);
    }
  };

  return (
    <main className="max-w-4xl mx-auto p-6 space-y-6">
      <h1 className="text-2xl font-semibold">YOLOv8 Segmentation (Browser)</h1>

      <div className="text-sm text-zinc-400">
        Status: <span className="text-zinc-200">{status}</span>
      </div>

      <div className="flex gap-2 items-center">
        <input
          type="file"
          accept="image/*"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="text-sm"
        />
        <button
          onClick={runInference}
          disabled={!file || status === "running" || !sessionRef.current}
          className="px-3 py-1 rounded bg-indigo-600 disabled:opacity-40"
        >
          ▶ Run
        </button>
      </div>

      {/* logs */}
      <div className="bg-black rounded p-3 font-mono text-xs h-36 overflow-auto">
        {logs.length === 0 ? <div className="opacity-50">waiting…</div> : logs.map((l, i) => <div key={i}>{l}</div>)}
      </div>

      {/* images */}
      <span className="text-sm mb-1">Original</span>
      {imgEl && (
        <div className="flex flex-wrap gap-4">
          <div className="flex flex-col items-center">
            <img src={imgEl.src} className="max-w-xs border border-zinc-700" />
          </div>

          {outputs.map((src, i) => (
            <div key={i} className="flex flex-col items-center">
              <span className="text-sm mb-1">Mask + Boxes</span>
              <img src={src} className="max-w-xs border border-zinc-700" />
            </div>
          ))}
        </div>
      )}
    </main>
  );
}