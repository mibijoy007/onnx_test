export function renderYOLOSeg(
  outputs: Record<string, any>,
  img: HTMLImageElement
) {
  const det = outputs[Object.keys(outputs)[0]].data as Float32Array;
  const proto = outputs[Object.keys(outputs)[1]].data as Float32Array;

  const numClasses = 80;
  const numMasks = 32;
  const stride = 4 + 1 + numClasses + numMasks;

  const protoW = 160;
  const protoH = 160;

  const imgW = img.width;
  const imgH = img.height;

  // ---------- prepare canvas ----------
  const canvas = document.createElement("canvas");
  canvas.width = imgW;
  canvas.height = imgH;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0);

  // reshape protos → [32][160][160]
  const protos: number[][][] = [];
  let p = 0;
  for (let m = 0; m < numMasks; m++) {
    const channel: number[][] = [];
    for (let y = 0; y < protoH; y++) {
      const row: number[] = [];
      for (let x = 0; x < protoW; x++) {
        row.push(proto[p++]);
      }
      channel.push(row);
    }
    protos.push(channel);
  }

  // ---------- iterate detections ----------
  for (let i = 0; i < det.length; i += stride) {
    const conf = det[i + 4];
    if (conf < 0.5) continue;

    // best class
    let bestCls = 0;
    let bestScore = 0;
    for (let c = 0; c < numClasses; c++) {
      const s = det[i + 5 + c];
      if (s > bestScore) {
        bestScore = s;
        bestCls = c;
      }
    }

    const score = conf * bestScore;
    if (score < 0.5) continue;

    // box (normalized → image)
    const cx = det[i] * imgW;
    const cy = det[i + 1] * imgH;
    const w = det[i + 2] * imgW;
    const h = det[i + 3] * imgH;

    const x1 = Math.max(0, Math.floor(cx - w / 2));
    const y1 = Math.max(0, Math.floor(cy - h / 2));
    const x2 = Math.min(imgW, Math.floor(cx + w / 2));
    const y2 = Math.min(imgH, Math.floor(cy + h / 2));

    // mask coeffs
    const coeffs = det.slice(
      i + 5 + numClasses,
      i + 5 + numClasses + numMasks
    );

    // ---------- build instance mask ----------
    const mask = new Float32Array(imgW * imgH);

    for (let y = y1; y < y2; y++) {
      for (let x = x1; x < x2; x++) {
        const px = Math.floor((x / imgW) * protoW);
        const py = Math.floor((y / imgH) * protoH);

        let sum = 0;
        for (let m = 0; m < numMasks; m++) {
          sum += coeffs[m] * protos[m][py][px];
        }

        const v = 1 / (1 + Math.exp(-sum)); // sigmoid
        if (v > 0.5) mask[y * imgW + x] = 1;
      }
    }

    // ---------- draw mask ----------
    ctx.fillStyle = "rgba(255,0,0,0.45)";
    for (let y = y1; y < y2; y++) {
      for (let x = x1; x < x2; x++) {
        if (mask[y * imgW + x]) {
          ctx.fillRect(x, y, 1, 1);
        }
      }
    }

    // ---------- draw box ----------
    ctx.strokeStyle = "red";
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  }

  return canvas;
}



// // lib/postprocess.ts
// // YOLOv8-Seg postprocess: single output image with boxes + masks

// const CONF_THRESH = 0.5;
// const IOU_THRESH = 0.5;

// const PROTO_C = 32;
// const STRIDE = 116;
// const MASK_OFFSET = STRIDE - PROTO_C;

// // ---------------- IoU ----------------
// function iou(a: number[], b: number[]) {
//   const x1 = Math.max(a[0], b[0]);
//   const y1 = Math.max(a[1], b[1]);
//   const x2 = Math.min(a[2], b[2]);
//   const y2 = Math.min(a[3], b[3]);
//   const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
//   const areaA = (a[2] - a[0]) * (a[3] - a[1]);
//   const areaB = (b[2] - b[0]) * (b[3] - b[1]);
//   return inter / (areaA + areaB - inter + 1e-6);
// }

// // ---------------- NMS ----------------
// function nms(dets: any[]) {
//   dets.sort((a, b) => b.score - a.score);
//   const keep: any[] = [];
//   while (dets.length) {
//     const best = dets.shift();
//     keep.push(best);
//     dets = dets.filter(d => iou(best.box, d.box) < IOU_THRESH);
//   }
//   return keep;
// }

// // ---------------- MAIN ----------------
// export function renderYOLOSeg(
//   outputs: Record<string, any>,
//   img: HTMLImageElement
// ): HTMLCanvasElement {
//   const tensors = Object.values(outputs);
//   if (tensors.length < 2) {
//     throw new Error("YOLOv8-seg expects det + proto outputs");
//   }

//   const det = tensors[0].data as Float32Array;
//   const proto = tensors[1].data as Float32Array;

//   const PROTO_HW = proto.length / PROTO_C;
//   const PROTO_H = Math.sqrt(PROTO_HW);
//   const PROTO_W = PROTO_H;

//   // ---- collect candidates ----
//   const candidates: any[] = [];

//   for (let i = 0; i < det.length; i += STRIDE) {
//     const score = det[i + 4];
//     if (score < CONF_THRESH) continue;

//     const cx = det[i];
//     const cy = det[i + 1];
//     const w = det[i + 2];
//     const h = det[i + 3];

//     candidates.push({
//       score,
//       box: [
//         (cx - w / 2) * img.width,
//         (cy - h / 2) * img.height,
//         (cx + w / 2) * img.width,
//         (cy + h / 2) * img.height,
//       ],
//       coeff: det.subarray(i + MASK_OFFSET, i + STRIDE),
//     });
//   }

//   const detections = nms(candidates);

//   // ---- draw base image ----
//   const canvas = document.createElement("canvas");
//   canvas.width = img.width;
//   canvas.height = img.height;
//   const ctx = canvas.getContext("2d")!;
//   ctx.drawImage(img, 0, 0);

//   const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
//   const data = imageData.data;

//   // ---- draw masks (YOLO style) ----
//   for (const d of detections) {
//     const mask = new Float32Array(PROTO_HW);

//     for (let p = 0; p < PROTO_HW; p++) {
//       let sum = 0;
//       for (let c = 0; c < PROTO_C; c++) {
//         sum += d.coeff[c] * proto[c * PROTO_HW + p];
//       }
//       mask[p] = 1 / (1 + Math.exp(-sum));
//     }

//     for (let y = 0; y < canvas.height; y++) {
//       for (let x = 0; x < canvas.width; x++) {
//         const mx = Math.floor((x / canvas.width) * PROTO_W);
//         const my = Math.floor((y / canvas.height) * PROTO_H);
//         if (mask[my * PROTO_W + mx] > 0.5) {
//           const i = (y * canvas.width + x) * 4;
//           data[i] = data[i] * 0.6 + 255 * 0.4; // red overlay
//         }
//       }
//     }
//   }

//   ctx.putImageData(imageData, 0, 0);

//   // ---- draw boxes on top ----
//   ctx.strokeStyle = "lime";
//   ctx.lineWidth = 2;
//   ctx.fillStyle = "lime";
//   ctx.font = "16px sans-serif";

//   for (const d of detections) {
//     const [x1, y1, x2, y2] = d.box;
//     ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
//     ctx.fillText(d.score.toFixed(2), x1, y1 - 4);
//   }

//   return canvas;
// }