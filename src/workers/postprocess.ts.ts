export function postprocess(
  outputs: any,
  image: ImageBitmap
): Blob[] {
  const boxes = outputs.boxes.data;
  const masks = outputs.masks.data;

  const results: Blob[] = [];

  for (let i = 0; i < boxes.length; i += 4) {
    const [x1, y1, x2, y2] = boxes.slice(i, i + 4).map(Math.round);

    const canvas = new OffscreenCanvas(x2 - x1, y2 - y1);
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(image, x1, y1, x2 - x1, y2 - y1, 0, 0, x2 - x1, y2 - y1);

    canvas.convertToBlob().then((blob) => {
      if (blob) results.push(blob);
    });
  }

  return results;
}