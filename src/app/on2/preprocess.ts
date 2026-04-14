import * as ort from "onnxruntime-web";

export function preprocess(
  img: HTMLImageElement,
  size = 640
): ort.Tensor {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;

  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, size, size);

  const { data } = ctx.getImageData(0, 0, size, size);

  const input = new Float32Array(3 * size * size);
  let p = 0;

  for (let i = 0; i < data.length; i += 4) {
    input[p++] = data[i] / 255;
    input[p++] = data[i + 1] / 255;
    input[p++] = data[i + 2] / 255;
  }

  return new ort.Tensor("float32", input, [1, 3, size, size]);
}