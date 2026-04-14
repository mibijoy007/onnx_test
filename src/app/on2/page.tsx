"use client";

import { useState } from "react";
import { getSession } from "@/app/on2/ort";
import { preprocess } from "@/app/on2/preprocess";
import { postprocess, renderSegMask } from "@/app/on2/postprocess";

type Status = "idle" | "loading" | "running" | "done" | "error";

export default function ClientSeg() {
    const [status, setStatus] = useState<Status>("idle");
    const [logs, setLogs] = useState<string[]>([]);
    const [inputSrc, setInputSrc] = useState<string | null>(null);
    const [outputs, setOutputs] = useState<string[]>([]);

    async function run(file: File) {
        try {
            setStatus("loading");
            setLogs([]);
            setOutputs([]);

            const imgUrl = URL.createObjectURL(file);
            setInputSrc(imgUrl);

            setLogs(["• loading model"]);
            const session = await getSession();

            await new Promise(requestAnimationFrame);

            setStatus("running");
            setLogs((l) => [...l, "• running inference"]);

            const img = new Image();
            img.src = imgUrl;
            await img.decode();

            const input = preprocess(img);

            const t0 = performance.now();
            //   const results = await session.run({ images: input });
            //   console.log(Object.keys(results));
            const dt = performance.now() - t0;

            //   const crops = postprocess(results, img);
            //   setOutputs(crops.map((c) => c.canvas.toDataURL()));

            const results = await session.run({ images: input });

            const maskCanvas = renderSegMask(results, img);
            setOutputs([maskCanvas.toDataURL()]);

            setLogs((l) => [...l, `✓ done (${dt.toFixed(0)}ms)`]);
            setStatus("done");
        } catch (e: any) {
            setStatus("error");
            setLogs((l) => [...l, `✗ ${e?.message ?? "error"}`]);
        }
    }

    const busy = status === "loading" || status === "running";

    return (
        <main className="max-w-5xl mx-auto p-6 space-y-6">
            <h1 className="text-xl font-semibold">
                YOLOv8 Segmentation — Client Only
            </h1>

            <input
                type="file"
                accept="image/*"
                disabled={busy}
                onChange={(e) => e.target.files && run(e.target.files[0])}
            />

            {busy && (
                <div className="text-indigo-400 animate-pulse">
                    Processing…
                </div>
            )}

            <div className="grid grid-cols-2 gap-4">
                <div>
                    <div className="text-sm text-zinc-400 mb-1">Input</div>
                    <div className="border border-zinc-700 bg-black aspect-square flex items-center justify-center">
                        {inputSrc && <img src={inputSrc} className="object-contain max-h-full" />}
                    </div>
                </div>

                <div>
                    <div className="text-sm text-zinc-400 mb-1">Outputs</div>
                    <div className="flex flex-wrap gap-2">
                        {outputs.map((src, i) => (
                            <img key={i} src={src} className="w-40 border border-zinc-700" />
                        ))}
                    </div>
                </div>
            </div>

            <div className="bg-black border border-zinc-800 rounded p-3 font-mono text-xs h-32 overflow-auto">
                {logs.map((l, i) => <div key={i}>{l}</div>)}
            </div>
        </main>
    );
}