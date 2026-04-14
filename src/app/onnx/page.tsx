"use client";

import { useEffect, useRef, useState } from "react";

export default function ClientSeg() {
  const workerRef = useRef<Worker | null>(null);
  const [outputs, setOutputs] = useState<string[]>([]);

  useEffect(() => {
    workerRef.current = new Worker(
      new URL("@/workers/yolo.worker.ts", import.meta.url),
      { type: "module" }
    );

    workerRef.current.onmessage = (e) => {
      setOutputs((prev) => [...prev, e.data]);
    };

    return () => workerRef.current?.terminate();
  }, []);

  async function handleUpload(file: File) {
    const bitmap = await createImageBitmap(file);
    workerRef.current?.postMessage(bitmap, [bitmap]);
  }

  return (
    <div className="flex justify-center items-center min-h-screen bg-gray-700">
      <input
        type="file"
        accept="image/*"
        onChange={(e) =>
          e.target.files && handleUpload(e.target.files[0])
        }
      />

      <h3>Outputs</h3>
      <div style={{ display: "flex", gap: 12 }}>
        {outputs.map((src, i) => (
          <img key={i} src={src} width={200} />
        ))}
      </div>
    </div>
  );
}