
// YoloDetectPage.tsx — pure detection (no seg/proto)
"use client";

import { useState, useRef, useEffect, ChangeEvent } from "react";
import * as ort from "onnxruntime-web";
import { MODEL1, MODEL2 } from "@/utils/model";

// ─── Config ───────────────────────────────────────────────
const MODEL_URL   = MODEL2;
const IMG_SIZE    = 640;
const CONF_THRESH = 0.45;
const IOU_THRESH  = 0.45;
const MASK_ALPHA  = 0.4;
const NUM_CLASSES = 1;   // ← change to match your model
// NM (32) removed — detection models have no mask coefficients

interface Det {
  box:   [number, number, number, number]; // x1 y1 x2 y2 in orig coords
  score: number;
  cls:   number;
}

export default function YoloDetectPage() {
  const [session,         setSession]         = useState<ort.InferenceSession | null>(null);
  const [status,          setStatus]          = useState("Loading model...");
  const [errorMsg,        setErrorMsg]        = useState<string | null>(null);
  const [imgSrc,          setImgSrc]          = useState<string | null>(null);
  const [origImg,         setOrigImg]         = useState<HTMLImageElement | null>(null);
  const [finalDetections, setFinalDetections] = useState<Det[]>([]);

  const fileRef        = useRef<HTMLInputElement>(null);
  const origCanvasRef  = useRef<HTMLCanvasElement>(null);
  const resultCanvasRef = useRef<HTMLCanvasElement>(null);
  const cropCanvasRef  = useRef<HTMLCanvasElement>(null);

  // ─── Load ONNX model ──────────────────────────────────────
  useEffect(() => {
    ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] })
      .then((s) => { setSession(s); setStatus("Model ready"); })
      .catch((e) => {
        setErrorMsg("Model load failed: " + (e as Error).message);
        setStatus("Model failed to load");
      });
  }, []);

  // ─── Load image ───────────────────────────────────────────
  const loadImage = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setImgSrc(url);
    const img = new Image();
    img.onload = () => {
      setOrigImg(img);
      setFinalDetections([]);
      if (origCanvasRef.current) {
        const c = origCanvasRef.current;
        c.width = img.width; c.height = img.height;
        c.getContext("2d")!.drawImage(img, 0, 0);
      }
      [resultCanvasRef, cropCanvasRef].forEach((r) => {
        const ctx = r.current?.getContext("2d");
        if (ctx) ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
      });
    };
    img.src = url;
  };

  // ─── Inference ────────────────────────────────────────────
  const runInference = async () => {
    if (!session || !origImg || !resultCanvasRef.current) return;
    setStatus("Running inference...");
    setErrorMsg(null);
    setFinalDetections([]);

    try {
      // ── Letterbox ──────────────────────────────────────────
      const ratio   = Math.min(IMG_SIZE / origImg.width, IMG_SIZE / origImg.height);
      const newW    = Math.round(origImg.width  * ratio);
      const newH    = Math.round(origImg.height * ratio);
      const padLeft = Math.round((IMG_SIZE - newW) / 2);
      const padTop  = Math.round((IMG_SIZE - newH) / 2);

      const prepCanvas = document.createElement("canvas");
      prepCanvas.width = prepCanvas.height = IMG_SIZE;
      const prepCtx = prepCanvas.getContext("2d")!;
      prepCtx.fillStyle = "#000000";
      prepCtx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);
      prepCtx.drawImage(origImg, padLeft, padTop, newW, newH);

      // ── CHW float32 ────────────────────────────────────────
      const pixels   = prepCtx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
      const inputArr = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
      let p = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        inputArr[p]                    = pixels[i]     / 255;
        inputArr[p + IMG_SIZE ** 2]    = pixels[i + 1] / 255;
        inputArr[p + 2 * IMG_SIZE ** 2] = pixels[i + 2] / 255;
        p++;
      }

      const inputTensor = new ort.Tensor("float32", inputArr, [1, 3, IMG_SIZE, IMG_SIZE]);
      const outputs     = await session.run({ images: inputTensor });

      // ── Parse output0 only (detection model has 1 output) ──
      // Shape: [1, 4+NUM_CLASSES, 8400]  (transposed from original)
      const detTensor = outputs.output0 as ort.Tensor;
      const det       = detTensor.data as Float32Array;

      const numPred  = 8400;
      const channels = 4 + NUM_CLASSES; // ← no NM here

      // Transpose [1, channels, 8400] → row-major [8400, channels]
      const preds = new Float32Array(numPred * channels);
      for (let i = 0; i < numPred; i++)
        for (let c = 0; c < channels; c++)
          preds[i * channels + c] = det[c * numPred + i];

      // ── Filter by confidence ───────────────────────────────
      const candidates: Det[] = [];
      for (let i = 0; i < numPred; i++) {
        const r  = i * channels;
        const cx = preds[r], cy = preds[r+1], w = preds[r+2], h = preds[r+3];

        let maxScore = -Infinity, bestCls = -1;
        for (let c = 0; c < NUM_CLASSES; c++) {
          const s = preds[r + 4 + c];
          if (s > maxScore) { maxScore = s; bestCls = c; }
        }
        if (maxScore < CONF_THRESH) continue;

        candidates.push({
          box:   [cx - w/2, cy - h/2, cx + w/2, cy + h/2],
          score: maxScore,
          cls:   bestCls,
        });
      }

      // ── NMS ────────────────────────────────────────────────
      const order = [...candidates.keys()].sort((a, b) => candidates[b].score - candidates[a].score);
      const keep: number[] = [];
      while (order.length > 0) {
        const idx = order.shift()!;
        keep.push(idx);
        for (let j = order.length - 1; j >= 0; j--) {
          const b1 = candidates[idx].box, b2 = candidates[order[j]].box;
          const iX1 = Math.max(b1[0], b2[0]), iY1 = Math.max(b1[1], b2[1]);
          const iX2 = Math.min(b1[2], b2[2]), iY2 = Math.min(b1[3], b2[3]);
          const inter = Math.max(0, iX2-iX1) * Math.max(0, iY2-iY1);
          const union = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter;
          if (inter / (union + 1e-6) > IOU_THRESH) order.splice(j, 1);
        }
      }

      // ── Map back to original image coords ──────────────────
      const final: Det[] = keep.map((k) => {
        const [x1, y1, x2, y2] = candidates[k].box;
        return {
          box: [
            Math.max(0,              (x1 - padLeft) / ratio),
            Math.max(0,              (y1 - padTop)  / ratio),
            Math.min(origImg.width,  (x2 - padLeft) / ratio),
            Math.min(origImg.height, (y2 - padTop)  / ratio),
          ] as [number,number,number,number],
          score: candidates[k].score,
          cls:   candidates[k].cls,
        };
      });

      setFinalDetections(final);

      // ── Draw boxes on result canvas ────────────────────────
      const ctx = resultCanvasRef.current.getContext("2d")!;
      ctx.canvas.width = origImg.width; ctx.canvas.height = origImg.height;
      ctx.drawImage(origImg, 0, 0);
      ctx.lineWidth = 3; ctx.font = "16px Arial";

      final.forEach((d) => {
        const [x1, y1, x2, y2] = d.box;
        const color = `hsl(${(d.cls * 137) % 360}, 100%, 60%)`;
        ctx.strokeStyle = color;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.globalAlpha = MASK_ALPHA;
        ctx.fillStyle = color;
        ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = "white";
        ctx.fillText(d.score.toFixed(2), x1 + 5, y1 + 20);
      });

      setStatus(`Done — ${final.length} detection(s)`);
    } catch (err: any) {
      setErrorMsg(err.message || "Inference failed");
      setStatus("Error — check console");
      console.error(err);
    }
  };

  // ─── Crop first detection ─────────────────────────────────
  const cropFirstDetection = () => {
    if (!origImg || !cropCanvasRef.current || finalDetections.length === 0) return;
    const [x1, y1, x2, y2] = finalDetections[0].box;
    const ix = Math.max(0, Math.floor(x1));
    const iy = Math.max(0, Math.floor(y1));
    const iw = Math.min(origImg.width  - ix, Math.ceil(x2 - x1));
    const ih = Math.min(origImg.height - iy, Math.ceil(y2 - y1));
    if (iw <= 0 || ih <= 0) { setStatus("Cannot crop — invalid box"); return; }
    const ctx = cropCanvasRef.current.getContext("2d")!;
    cropCanvasRef.current.width = iw; cropCanvasRef.current.height = ih;
    ctx.drawImage(origImg, ix, iy, iw, ih, 0, 0, iw, ih);
    setStatus(`Cropped first detection (${iw}×${ih})`);
  };

  // ─── UI ───────────────────────────────────────────────────
  return (
    <div style={{ padding: 24, background: "#0f0f1a", color: "white", minHeight: "100vh" }}>
      <h1 style={{ marginBottom: 16 }}>YOLO Detection + Crop First Box</h1>
      {errorMsg && <p style={{ color: "#ff6b6b", marginBottom: 16 }}>{errorMsg}</p>}
      <p style={{ marginBottom: 24 }}>{status}</p>

      <div style={{ marginBottom: 32, display: "flex", gap: 16, flexWrap: "wrap" }}>
        <input type="file" accept="image/*" ref={fileRef} onChange={loadImage} />
        <button onClick={runInference} disabled={!session || !origImg}
          style={{ padding: "10px 20px", background: session && origImg ? "#4ecdc4" : "#555",
            color: "white", border: "none", borderRadius: 6, cursor: session && origImg ? "pointer" : "not-allowed" }}>
          Run Inference
        </button>
        <button onClick={cropFirstDetection} disabled={finalDetections.length === 0}
          style={{ padding: "10px 20px", background: finalDetections.length > 0 ? "#ff9800" : "#555",
            color: "white", border: "none", borderRadius: 6, cursor: finalDetections.length > 0 ? "pointer" : "not-allowed" }}>
          Crop First Detection
        </button>
      </div>

      <div style={{ display: "flex", gap: 32, flexWrap: "wrap" }}>
        <div><h3>Original</h3>      <canvas ref={origCanvasRef}   style={{ maxWidth: 500, border: "1px solid #444" }} /></div>
        <div><h3>Result (boxes)</h3> <canvas ref={resultCanvasRef} style={{ maxWidth: 500, border: "1px solid #444" }} /></div>
        <div><h3>Cropped First Box</h3><canvas ref={cropCanvasRef}   style={{ maxWidth: 500, border: "1px solid #444" }} /></div>
      </div>
    </div>
  );
}
