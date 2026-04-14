import * as ort from "onnxruntime-web";

let session: ort.InferenceSession | null = null;

export async function getSession() {
  if (session) return session;

//   ort.env.wasm.wasmPaths = "/ort-wasm/";

  session = await ort.InferenceSession.create(
    "/models/best-ds8-seg.onnx",
    {
      executionProviders: ["webgpu", "wasm"],
    }
  );

  return session;
}