"use client";

import { useEffect, useRef, useState } from "react";

type Status =
  | "idle"
  | "model-loading"
  | "model-ready"
  | "running"
  | "done"
  | "error";

type WorkerMsg =
  | { type: "status"; value: Status }
  | { type: "result"; url: string }
  | { type: "done"; ms: number }
  | { type: "error"; message: string };

export default function ClientSeg() {
  const workerRef = useRef<Worker | null>(null);

  const [status, setStatus] = useState<Status>("idle");
  const [file, setFile] = useState<File | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [outputs, setOutputs] = useState<string[]>([]);

  // ✅ Effect = subscribe to external system
  useEffect(() => {
    const worker = new Worker(
      new URL("@/workers/yolo.worker.ts", import.meta.url),
      { type: "module" }
    );

    const onMessage = (e: MessageEvent<WorkerMsg>) => {
      const msg = e.data;

      if (msg.type === "status") {
        setStatus(msg.value);
        setLogs((l) => [...l, `• ${msg.value}`]);
      }

      if (msg.type === "result") {
        setOutputs((o) => [...o, msg.url]);
      }

      if (msg.type === "done") {
        setStatus("done");
        setLogs((l) => [...l, `✓ done in ${msg.ms} ms`]);
      }

      if (msg.type === "error") {
        setStatus("error");
        setLogs((l) => [...l, `✗ ${msg.message}`]);
      }
    };

    worker.addEventListener("message", onMessage);
    workerRef.current = worker;

    // ✅ cleanup = unsubscribe
    return () => {
      worker.removeEventListener("message", onMessage);
      worker.terminate();
    };
  }, []);

  // ✅ user action = explicit transition
  function start() {
    if (!file || !workerRef.current) return;

    setLogs([]);
    setOutputs([]);
    setStatus("idle"); // UI reset only
    workerRef.current.postMessage(file);
  }

  return (
    <main className="max-w-3xl mx-auto p-6 space-y-4">
      <h1 className="text-xl font-semibold">
        YOLOv8 Segmentation (Browser)
      </h1>

      <div className="text-sm text-zinc-400">
        Status: <span className="text-zinc-200">{status}</span>
      </div>

      <div className="flex gap-2 items-center">
        <input
          type="file"
          accept="image/*"
          onChange={(e) =>
            setFile(e.target.files?.[0] ?? null)
          }
          className="text-sm"
        />

        <button
          onClick={start}
          disabled={!file || status === "running"}
          className="px-3 py-1 cursor-pointer rounded bg-indigo-600 disabled:opacity-40"
        >
          ▶ Start
        </button>
      </div>

      <div className="bg-black rounded p-3 font-mono text-xs h-40 overflow-auto">
        {logs.length === 0 && (
          <div className="opacity-50">waiting… {logs}</div>
        )}
        {logs.map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>

      <div className="flex flex-wrap gap-3">
        {outputs.map((src, i) => (
          <img
            key={i}
            src={src}
            className="w-40 border border-zinc-700"
          />
        ))}
      </div>
    </main>
  );
}