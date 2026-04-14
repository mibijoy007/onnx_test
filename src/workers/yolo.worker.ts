/// <reference lib="webworker" />

import * as ort from "onnxruntime-web";
import { preprocess } from "@/workers/preprocess";

let session: ort.InferenceSession | null = null;

async function loadModel() {
  if (!session) {
    postMessage({ type: "status", value: "model-loading" });

    // session = await ort.InferenceSession.create("/models/yolov8-seg.onnx", {
    //   executionProviders: ["webgpu", "wasm"],
    // });
    // const modelUrl = new URL("/models/yolov8-seg.onnx", import.meta.url).toString();

     const modelUrl = `${self.location.origin}/models/yolov8-seg.onnx`; 
session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["webgpu","wasm"] ,});
// session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["webgpu","wasm"] ,wasmPaths: `${self.location.origin}/ort-wasm/`,});

    postMessage({ type: "status", value: "model-ready" });
  }
}

self.onmessage = async (e: MessageEvent<File>) => {
  try {
    await loadModel();

    postMessage({ type: "status", value: "running" });
    const t0 = performance.now();

    const bitmap = await createImageBitmap(e.data);

    // draw image to offscreen canvas
    const canvas = new OffscreenCanvas(640, 640);
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(bitmap, 0, 0, 640, 640);

    // preprocess
    const imgData = ctx.getImageData(0, 0, 640, 640);
    const input = preprocess(imgData);

    // run inference
    const outputs = await session!.run({
      images: new ort.Tensor("float32", input, [1, 3, 640, 640]),
    });

    // placeholder crop logic (replace with real postprocess)
    const crop = new OffscreenCanvas(200, 200);
    crop.getContext("2d")!.drawImage(
      bitmap,
      50,
      50,
      200,
      200,
      0,
      0,
      200,
      200
    );

    const blob = await crop.convertToBlob();
    postMessage({ type: "result", url: URL.createObjectURL(blob) });

    postMessage({ type: "done", ms: performance.now() - t0 });
  } catch (err: any) {
    postMessage({ type: "error", message: err?.message ?? "worker error" });
  }
};




// import * as ort from "onnxruntime-web";
// import { preprocess } from "@/workers/preprocess";
// import { postprocess } from "@/workers/postprocess.ts";

// let session: ort.InferenceSession | null = null;

// async function loadModel() {
//   if (!session) {
//     session = await ort.InferenceSession.create(
//       "/models/yolov8-seg.onnx",
//       { executionProviders: ["webgpu", "wasm"] }
//     );
//   }
// }

// self.onmessage = async (e) => {
//   await loadModel();

//   const imageBitmap = e.data as ImageBitmap;

//   const canvas = new OffscreenCanvas(640, 640);
//   const ctx = canvas.getContext("2d")!;
//   ctx.drawImage(imageBitmap, 0, 0, 640, 640);

//   const imageData = ctx.getImageData(0, 0, 640, 640);
//   const input = preprocess(imageData);

//   const outputs = await session!.run({
//     images: new ort.Tensor("float32", input, [1, 3, 640, 640]),
//   });

//   const crops = postprocess(outputs, imageBitmap);

//   for (const blob of crops) {
//     const url = URL.createObjectURL(blob);
//     self.postMessage(url);
//   }
// };