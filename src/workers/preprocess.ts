export function preprocess(img: ImageData): Float32Array {
  const { data, width, height } = img;
  const out = new Float32Array(3 * width * height);

  for (let i = 0; i < width * height; i++) {
    out[i] = data[i * 4] / 255;
    out[i + width * height] = data[i * 4 + 1] / 255;
    out[i + 2 * width * height] = data[i * 4 + 2] / 255;
  }

  return out;
}