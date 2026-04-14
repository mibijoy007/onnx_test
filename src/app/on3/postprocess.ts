// lib/postprocess.ts
// YOLOv8-Seg postprocess: bounding boxes + mask overlay

export type SegResult = {
  score: number;
  box: [number, number, number, number]; // x1,y1,x2,y2
  canvas: HTMLCanvasElement;             // mask overlay
};

export function postprocess(
  outputs: Record<string, any>,
  img: HTMLImageElement
): SegResult[] {
  const tensors = Object.values(outputs);
  if (tensors.length < 2) {
    throw new Error("Expected YOLOv8-seg outputs: det + proto");
  }

  const det = tensors[0].data as Float32Array;
  const proto = tensors[1].data as Float32Array;

  const PROTO_C = 32;
  const PROTO_HW = proto.length / PROTO_C;
  const PROTO_H = Math.round(Math.sqrt(PROTO_HW));
  const PROTO_W = PROTO_H;

  const CONF_THRESH = 0.4;
  const results: SegResult[] = [];

  // ---- loop over detections ----
  const STRIDE = 116;
  const MASK_OFFSET = STRIDE - PROTO_C;

  for (let i = 0; i < det.length; i += STRIDE) {
    const conf = det[i + 4];
    if (conf < CONF_THRESH) continue;

    const cx = det[i];
    const cy = det[i + 1];
    const w = det[i + 2];
    const h = det[i + 3];

    const x1 = Math.max(0, (cx - w / 2) * img.width);
    const y1 = Math.max(0, (cy - h / 2) * img.height);
    const x2 = Math.min(img.width, (cx + w / 2) * img.width);
    const y2 = Math.min(img.height, (cy + h / 2) * img.height);

    // ---- generate mask for this detection ----
    const coeff = det.subarray(i + MASK_OFFSET, i + STRIDE);
    const mask = new Float32Array(PROTO_HW);

    for (let p = 0; p < PROTO_HW; p++) {
      let sum = 0;
      for (let c = 0; c < PROTO_C; c++) {
        sum += coeff[c] * proto[c * PROTO_HW + p];
      }
      mask[p] = 1 / (1 + Math.exp(-sum)); // sigmoid
    }

    // ---- render mask overlay on full-size canvas ----
    const canvas = document.createElement("canvas");
    canvas.width = img.width;
    canvas.height = img.height;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(img, 0, 0);

    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = imageData.data;

    const MASK_ALPHA = 0.4;
    const MASK_COLOR = [255, 0, 0]; // red

    for (let y = Math.floor(y1); y < Math.floor(y2); y++) {
      for (let x = Math.floor(x1); x < Math.floor(x2); x++) {
        const mx = Math.floor(((x - x1) / (x2 - x1)) * PROTO_W);
        const my = Math.floor(((y - y1) / (y2 - y1)) * PROTO_H);
        const m = mask[my * PROTO_W + mx];
        if (m > 0.5) {
          const idx = (y * canvas.width + x) * 4;
          data[idx]     = data[idx] * (1 - MASK_ALPHA) + MASK_COLOR[0] * MASK_ALPHA;
          data[idx + 1] = data[idx + 1] * (1 - MASK_ALPHA) + MASK_COLOR[1] * MASK_ALPHA;
          data[idx + 2] = data[idx + 2] * (1 - MASK_ALPHA) + MASK_COLOR[2] * MASK_ALPHA;
        }
      }
    }

    ctx.putImageData(imageData, 0, 0);

    results.push({
      score: conf,
      box: [x1, y1, x2, y2],
      canvas,
    });
  }

  return results;
}

// ---- helper: draw bounding boxes on top ----
export function drawBoxes(
  canvas: HTMLCanvasElement,
  boxes: SegResult[]
) {
  const ctx = canvas.getContext("2d")!;
  ctx.lineWidth = 2;
  ctx.strokeStyle = "lime";
  ctx.font = "16px sans-serif";
  ctx.fillStyle = "lime";

  for (const r of boxes) {
    const [x1, y1, x2, y2] = r.box;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillText(r.score.toFixed(2), x1, y1 - 4);
  }
}