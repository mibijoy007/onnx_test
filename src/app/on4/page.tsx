"use client";

import { useEffect, useRef, useState } from "react";
import * as ort from "onnxruntime-web";
import { renderYOLOSeg } from "@/app/on4/postprocess";

type Status =
  | "idle"
  | "model-loading"
  | "model-ready"
  | "running"
  | "done"
  | "error";

export default function ClientSeg() {
  const sessionRef = useRef<ort.InferenceSession | null>(null);

  const [status, setStatus] = useState<Status>("idle");
  const [logs, setLogs] = useState<string[]>([]);
  const [inputSrc, setInputSrc] = useState<string | null>(null);
  const [outputSrc, setOutputSrc] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);

  // ---------- load model once ----------
  useEffect(() => {
    const load = async () => {
      try {
        setStatus("model-loading");
        setLogs(["• loading model"]);

        // ort.env.wasm.wasmPaths = "/ort-wasm/";

        sessionRef.current = await ort.InferenceSession.create(
          "/models/best-ds8-seg.onnx",
          {
            executionProviders: ["webgpu", "wasm"],
          }
        );

        setStatus("model-ready");
        setLogs((l) => [...l, "✓ model ready"]);
      } catch (e: any) {
        setStatus("error");
        setLogs([`✗ model load failed: ${e?.message}`]);
      }
    };

    load();
  }, []);

  // ---------- run inference ----------
  const run = async () => {
    if (!file || !sessionRef.current) return;

    try {
      setStatus("running");
      setLogs(["• running inference"]);
      setOutputSrc(null);

      // load image
      const imgUrl = URL.createObjectURL(file);
      setInputSrc(imgUrl);

      const img = new Image();
      img.src = imgUrl;
      await img.decode();

      // preprocess (YOLO expects 640x640, NCHW)
      const SIZE = 640;
      const canvas = document.createElement("canvas");
      canvas.width = SIZE;
      canvas.height = SIZE;
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, 0, 0, SIZE, SIZE);

      const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
      const input = new Float32Array(1 * 3 * SIZE * SIZE);

      let p = 0;
      for (let i = 0; i < data.length; i += 4) {
        input[p++] = data[i] / 255;
        input[p++] = data[i + 1] / 255;
        input[p++] = data[i + 2] / 255;
      }

      const feeds = {
        images: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]),
      };

      const t0 = performance.now();
      const outputs = await sessionRef.current.run(feeds);
      const dt = performance.now() - t0;

      // YOLO-style render (single image)
      // const outCanvas = renderYOLOSeg(outputs, img);  
      console.log({outputs,img});
      
      // setOutputSrc(outCanvas.toDataURL());

      setStatus("done");
      setLogs((l) => [...l, `✓ done in ${dt.toFixed(0)}ms`]);
    } catch (e: any) {
      setStatus("error");
      setLogs((l) => [...l, `✗ ${e?.message ?? "inference error"}`]);
    }
  };

  const busy = status === "model-loading" || status === "running";

  return (
    <main className="max-w-5xl mx-auto p-6 space-y-6">
      <header>
        <h1 className="text-xl font-semibold">
          YOLOv8 Segmentation — Browser
        </h1>
        <p className="text-sm text-zinc-400">
          Single-image YOLO-style output (mask + boxes)
        </p>
      </header>

      {/* controls */}
      <div className="flex items-center gap-3">
        <input
          type="file"
          accept="image/*"
          disabled={busy}
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="text-sm"
        />

        <button
          onClick={run}
          disabled={!file || busy || status !== "model-ready"}
          className="px-3 py-1 rounded bg-indigo-600 disabled:opacity-40"
        >
          ▶ Run
        </button>

        <span className="text-sm text-zinc-400">
          {status}
        </span>
      </div>

      {/* logs */}
      <div className="bg-black border border-zinc-800 rounded p-3 font-mono text-xs h-28 overflow-auto">
        {logs.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>

      {/* images */}
      <div className="grid grid-cols-2 gap-4">
        <div>
          <div className="text-sm text-zinc-400 mb-1">Original</div>
          <div className="border border-zinc-700 bg-black aspect-square flex items-center justify-center">
            {inputSrc ? (
              <img src={inputSrc} className="object-contain max-h-full" />
            ) : (
              <span className="text-xs opacity-40">no image</span>
            )}
          </div>
        </div>

        <div>
          <div className="text-sm text-zinc-400 mb-1">
            YOLO Output
          </div>
          <div className="border border-zinc-700 bg-black aspect-square flex items-center justify-center">
            {outputSrc ? (
              <img src={outputSrc} className="object-contain max-h-full" />
            ) : (
              <span className="text-xs opacity-40">
                waiting…
              </span>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}