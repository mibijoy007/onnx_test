// lib/postprocess.ts
// YOLOv8-Seg mask rendering with transparent overlay

export function renderSegMask(
  outputs: Record<string, any>,
  img: HTMLImageElement
): HTMLCanvasElement {
  // ---- 1. Extract tensors robustly ----
  const tensors = Object.values(outputs);
  if (tensors.length < 2) {
    throw new Error("Expected YOLOv8-seg outputs: det + proto");
  }

  // NOTE:
  // det  : [num_det, 116]
  // proto: [32, 160, 160]  (usually)
  const det = tensors[0].data as Float32Array;
  const proto = tensors[1].data as Float32Array;

  // ---- 2. Proto shape ----
  const PROTO_C = 32;
  const PROTO_HW = proto.length / PROTO_C; // e.g. 160*160
  const PROTO_H = Math.round(Math.sqrt(PROTO_HW));
  const PROTO_W = PROTO_H;

  // ---- 3. Accumulate mask (union of all detections) ----
  const CONF_THRESH = 0.4;
  const mask = new Float32Array(PROTO_HW);

  // YOLOv8-seg detection layout:
  // [cx, cy, w, h, conf, cls..., mask_coeff(32)]
  const STRIDE = 116;
  const MASK_OFFSET = STRIDE - PROTO_C;

  for (let i = 0; i < det.length; i += STRIDE) {
    const conf = det[i + 4];
    if (conf < CONF_THRESH) continue;

    const coeff = det.subarray(i + MASK_OFFSET, i + STRIDE);

    for (let p = 0; p < PROTO_HW; p++) {
      let sum = 0;
      for (let c = 0; c < PROTO_C; c++) {
        sum += coeff[c] * proto[c * PROTO_HW + p];
      }
      const v = 1 / (1 + Math.exp(-sum)); // sigmoid
      if (v > mask[p]) mask[p] = v;       // union
    }
  }

  // ---- 4. Draw original image ----
  const canvas = document.createElement("canvas");
  canvas.width = img.width;
  canvas.height = img.height;

  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0);

  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const data = imageData.data;

  // ---- 5. Overlay transparent mask ----
  const MASK_R = 255;
  const MASK_G = 0;
  const MASK_B = 0;
  const MASK_ALPHA = 0.4; // 0–1 transparency
  const MASK_THRESH = 0.5;

  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      const mx = Math.floor((x / canvas.width) * PROTO_W);
      const my = Math.floor((y / canvas.height) * PROTO_H);
      const m = mask[my * PROTO_W + mx];

      if (m > MASK_THRESH) {
        const i = (y * canvas.width + x) * 4;

        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];

        // alpha blend
        data[i]     = r * (1 - MASK_ALPHA) + MASK_R * MASK_ALPHA;
        data[i + 1] = g * (1 - MASK_ALPHA) + MASK_G * MASK_ALPHA;
        data[i + 2] = b * (1 - MASK_ALPHA) + MASK_B * MASK_ALPHA;
        // alpha channel unchanged
      }
    }
  }

  ctx.putImageData(imageData, 0, 0);
  return canvas;
}

// export type SegResult = {
//   score: number;
//   box: [number, number, number, number];
//   canvas: HTMLCanvasElement;
// };

// const CONF = 0.4;

// export function postprocess(
//   outputs: Record<string, any>,
//   img: HTMLImageElement
// ): SegResult[] {
//   // ✅ robust tensor extraction
//   const tensors = Object.values(outputs);

//   if (tensors.length < 2) {
//     throw new Error("Expected detection + proto outputs");
//   }

//   const det = tensors[0].data as Float32Array;
//   const proto = tensors[1].data as Float32Array;

//   const results: SegResult[] = [];

//   const PROTO_C = 32;
//   const PROTO_HW = proto.length / PROTO_C; // 160*160 usually

//   for (let i = 0; i < det.length; i += 116) {
//     const score = det[i + 4];
//     if (score < CONF) continue;

//     const cx = det[i];
//     const cy = det[i + 1];
//     const w = det[i + 2];
//     const h = det[i + 3];

//     const x1 = Math.max(0, (cx - w / 2) * img.width);
//     const y1 = Math.max(0, (cy - h / 2) * img.height);
//     const x2 = Math.min(img.width, (cx + w / 2) * img.width);
//     const y2 = Math.min(img.height, (cy + h / 2) * img.height);

//     const cw = Math.max(1, x2 - x1);
//     const ch = Math.max(1, y2 - y1);

//     const canvas = document.createElement("canvas");
//     canvas.width = cw;
//     canvas.height = ch;
//     canvas.getContext("2d")!.drawImage(
//       img,
//       x1, y1, cw, ch,
//       0, 0, cw, ch
//     );

//     results.push({
//       score,
//       box: [x1, y1, x2, y2],
//       canvas,
//     });
//   }

//   return results;
// }

// // export type SegResult = {
// //   score: number;
// //   box: [number, number, number, number];
// //   canvas: HTMLCanvasElement;
// // };

// // const CONF_THRESH = 0.4;

// // export function postprocess(
// //   outputs: any,
// //   img: HTMLImageElement,
// //   inputSize = 640
// // ): SegResult[] {
// //   const proto = outputs.proto.data as Float32Array;     // [32,160,160]
// //   const dets = outputs.output0.data as Float32Array;    // [N,?]

// //   const results: SegResult[] = [];

// //   const protoC = 32;
// //   const protoH = 160;
// //   const protoW = 160;

// //   for (let i = 0; i < dets.length; i += 116) {
// //     const score = dets[i + 4];
// //     if (score < CONF_THRESH) continue;

// //     const cx = dets[i];
// //     const cy = dets[i + 1];
// //     const w = dets[i + 2];
// //     const h = dets[i + 3];

// //     const maskCoeff = dets.slice(i + 84, i + 116);

// //     // decode mask
// //     const mask = new Float32Array(protoH * protoW);

// //     for (let p = 0; p < protoH * protoW; p++) {
// //       let sum = 0;
// //       for (let c = 0; c < protoC; c++) {
// //         sum += maskCoeff[c] * proto[c * protoH * protoW + p];
// //       }
// //       mask[p] = 1 / (1 + Math.exp(-sum));
// //     }

// //     const x1 = Math.max(0, (cx - w / 2) * img.width);
// //     const y1 = Math.max(0, (cy - h / 2) * img.height);
// //     const x2 = Math.min(img.width, (cx + w / 2) * img.width);
// //     const y2 = Math.min(img.height, (cy + h / 2) * img.height);

// //     const cw = Math.max(1, x2 - x1);
// //     const ch = Math.max(1, y2 - y1);

// //     const canvas = document.createElement("canvas");
// //     canvas.width = cw;
// //     canvas.height = ch;

// //     const ctx = canvas.getContext("2d")!;
// //     ctx.drawImage(img, x1, y1, cw, ch, 0, 0, cw, ch);

// //     results.push({
// //       score,
// //       box: [x1, y1, x2, y2],
// //       canvas,
// //     });
// //   }

// //   return results;
// // }