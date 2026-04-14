"use client";
//it's working!!! now the cropping part
import { useState, useRef, useEffect, ChangeEvent } from "react";
import * as ort from "onnxruntime-web";

const MODEL_URL = "models/best-ds8-seg.onnx"; // ← your model path in /public/

const IMG_SIZE = 640;
const CONF_THRESH = 0.45;
const IOU_THRESH = 0.45;
const MASK_ALPHA = 0.4;
const NUM_CLASSES = 1; // ← CHANGE THIS to your actual nc if custom model (not COCO)
const NM = 32;          // mask coefficients — usually fixed at 32 for YOLOv8/v11 seg

export default function YoloSegPage() {
  const [session, setSession] = useState<ort.InferenceSession | null>(null);
  const [status, setStatus] = useState("Loading model...");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fileRef = useRef<HTMLInputElement>(null);
  const origCanvasRef = useRef<HTMLCanvasElement>(null);
  const resultCanvasRef = useRef<HTMLCanvasElement>(null);

  const [imgSrc, setImgSrc] = useState<string | null>(null);
  const [origImg, setOrigImg] = useState<HTMLImageElement | null>(null);

  // Load model
  useEffect(() => {
    ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    })
      .then(setSession)
      .catch((e) => {
        setErrorMsg("Model load failed: " + (e as Error).message);
        setStatus("Model failed to load");
      });
  }, []);

  const loadImage = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const url = URL.createObjectURL(file);
    setImgSrc(url);

    const img = new Image();
    img.onload = () => {
      setOrigImg(img);
      if (origCanvasRef.current) {
        const c = origCanvasRef.current;
        c.width = img.width;
        c.height = img.height;
        c.getContext("2d")!.drawImage(img, 0, 0);
      }
    };
    img.src = url;
  };

  const runInference = async () => {
    if (!session || !origImg || !resultCanvasRef.current) return;

    setStatus("Running inference...");
    setErrorMsg(null);

    try {
      // Letterbox preprocess
      const ratio = Math.min(IMG_SIZE / origImg.width, IMG_SIZE / origImg.height);
      const newW = Math.round(origImg.width * ratio);
      const newH = Math.round(origImg.height * ratio);
      const padLeft = Math.round((IMG_SIZE - newW) / 2);
      const padTop = Math.round((IMG_SIZE - newH) / 2);

      const prepCanvas = document.createElement("canvas");
      prepCanvas.width = IMG_SIZE;
      prepCanvas.height = IMG_SIZE;
      const prepCtx = prepCanvas.getContext("2d")!;
      prepCtx.fillStyle = "#000000";
      prepCtx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);
      prepCtx.drawImage(origImg, padLeft, padTop, newW, newH);

      const pixels = prepCtx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
      const inputArr = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
      let p = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        inputArr[p]                     = pixels[i]     / 255;
        inputArr[p + IMG_SIZE ** 2]     = pixels[i + 1] / 255;
        inputArr[p + 2 * IMG_SIZE ** 2] = pixels[i + 2] / 255;
        p++;
      }

      const inputTensor = new ort.Tensor("float32", inputArr, [1, 3, IMG_SIZE, IMG_SIZE]);

      const outputs = await session.run({ images: inputTensor });
      const detTensor = outputs.output0 as ort.Tensor;
      const protoTensor = outputs.output1 as ort.Tensor;

      const det = detTensor.data as Float32Array;
      const proto = protoTensor.data as Float32Array;

      const numPred = 8400;
      const channels = 4 + NUM_CLASSES + NM;

      // Transpose to shape [8400, channels]
      const preds = new Float32Array(numPred * channels);
      for (let i = 0; i < numPred; i++) {
        for (let c = 0; c < channels; c++) {
          preds[i * channels + c] = det[c * numPred + i];
        }
      }

      interface Det {
        box: [number, number, number, number];
        score: number;
        cls: number;
      }

      const candidates: Det[] = [];

      for (let i = 0; i < numPred; i++) {
        const rowStart = i * channels;
        const cx = preds[rowStart + 0];
        const cy = preds[rowStart + 1];
        const w  = preds[rowStart + 2];
        const h  = preds[rowStart + 3];

        let maxScore = -Infinity;
        let bestCls = -1;
        for (let c = 0; c < NUM_CLASSES; c++) {
          const s = preds[rowStart + 4 + c];
          if (s > maxScore) {
            maxScore = s;
            bestCls = c;
          }
        }

        if (maxScore < CONF_THRESH) continue;

        const x1 = cx - w / 2;
        const y1 = cy - h / 2;
        const x2 = cx + w / 2;
        const y2 = cy + h / 2;

        candidates.push({
          box: [x1, y1, x2, y2],
          score: maxScore,
          cls: bestCls,
        });
      }

      // NMS
      const order = [...candidates.keys()].sort((a, b) => candidates[b].score - candidates[a].score);
      const keep: number[] = [];

      while (order.length > 0) {
        const idx = order.shift()!;
        keep.push(idx);

        for (let j = order.length - 1; j >= 0; j--) {
          const jdx = order[j];
          const b1 = candidates[idx].box;
          const b2 = candidates[jdx].box;

          const interX1 = Math.max(b1[0], b2[0]);
          const interY1 = Math.max(b1[1], b2[1]);
          const interX2 = Math.min(b1[2], b2[2]);
          const interY2 = Math.min(b1[3], b2[3]);
          const interArea = Math.max(0, interX2 - interX1) * Math.max(0, interY2 - interY1);

          const area1 = (b1[2] - b1[0]) * (b1[3] - b1[1]);
          const area2 = (b2[2] - b2[0]) * (b2[3] - b2[1]);
          const unionArea = area1 + area2 - interArea;

          if (interArea / (unionArea + 1e-6) > IOU_THRESH) {
            order.splice(j, 1);
          }
        }
      }

      // Draw final kept detections
      const ctx = resultCanvasRef.current.getContext("2d")!;
      ctx.canvas.width = origImg.width;
      ctx.canvas.height = origImg.height;
      ctx.drawImage(origImg, 0, 0);

      ctx.lineWidth = 3;
      ctx.font = "16px Arial";

      keep.forEach((k) => {
        const det = candidates[k];
        const [x1, y1, x2, y2] = det.box;

        // Undo letterbox scaling
        const finalX1 = Math.max(0, (x1 - padLeft) / ratio);
        const finalY1 = Math.max(0, (y1 - padTop) / ratio);
        const finalX2 = Math.min(origImg.width, (x2 - padLeft) / ratio);
        const finalY2 = Math.min(origImg.height, (y2 - padTop) / ratio);

        const hue = (det.cls * 137) % 360;
        const color = `hsl(${hue}, 100%, 60%)`;

        ctx.strokeStyle = color;
        ctx.strokeRect(finalX1, finalY1, finalX2 - finalX1, finalY2 - finalY1);

        ctx.globalAlpha = MASK_ALPHA;
        ctx.fillStyle = color;
        ctx.fillRect(finalX1, finalY1, finalX2 - finalX1, finalY2 - finalY1);
        ctx.globalAlpha = 1.0;

        ctx.fillStyle = "white";
        ctx.fillText(det.score.toFixed(2), finalX1 + 5, finalY1 + 20);
      });

      setStatus(`Done — ${keep.length} final detections after NMS`);
    } catch (err: any) {
      setErrorMsg(err.message || "Inference failed");
      setStatus("Error — check browser console (F12)");
      console.error(err);
    }
  };

  return (
    <div style={{ padding: 24, background: "#0f0f1a", color: "white", minHeight: "100vh" }}>
      <h1 style={{ marginBottom: 16 }}>YOLO Segmentation – Final Results</h1>

      {errorMsg && <p style={{ color: "#ff6b6b", marginBottom: 16 }}>{errorMsg}</p>}
      <p style={{ marginBottom: 24 }}>{status}</p>

      <div style={{ marginBottom: 32 }}>
        <input type="file" accept="image/*" ref={fileRef} onChange={loadImage} style={{ marginRight: 16 }} />
        <button
          onClick={runInference}
          disabled={!session || !origImg}
          style={{
            padding: "10px 20px",
            background: session && origImg ? "#4ecdc4" : "#555",
            color: "white",
            border: "none",
            borderRadius: 6,
            cursor: session && origImg ? "pointer" : "not-allowed",
          }}
        >
          Run → Final Result
        </button>
      </div>

      <div style={{ display: "flex", gap: 40, flexWrap: "wrap" }}>
        <div>
          <h3>Original</h3>
          <canvas ref={origCanvasRef} style={{ maxWidth: 560, border: "1px solid #444" }} />
        </div>
        <div>
          <h3>Final Result</h3>
          <canvas ref={resultCanvasRef} style={{ maxWidth: 560, border: "1px solid #444" }} />
        </div>
      </div>

      {imgSrc && (
        <div style={{ marginTop: 32 }}>
          <img src={imgSrc} alt="preview" style={{ maxWidth: 300, border: "1px solid #555" }} />
        </div>
      )}
    </div>
  );
}