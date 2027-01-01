import React, { useEffect, useState } from "react";
import { Download, RefreshCw, Save } from "lucide-react";
import {
  ClipDetail,
  exportClip,
  fetchClipDetail,
  getClipVideoUrl,
  renderEditClip,
} from "../lib/api";

interface EditorPageProps {
  clipId: string | null;
}

const FRAME_MODES = [
  {
    id: "BLUR_9_16",
    title: "9:16 with Blur",
    subtitle: "1080×1920 · Full video over blurred backdrop",
    ratioBox: "w-6 h-10 bg-indigo-500/30 border-indigo-400",
  },
  {
    id: "BLANK_9_16",
    title: "9:16 with Blank",
    subtitle: "1080×1920 · Full video with clean black bars",
    ratioBox: "w-6 h-10 bg-black border-zinc-500",
  },
  {
    id: "ORIGINAL",
    title: "Original Full Size",
    subtitle: "Keeps exact recorded 16:9 or 9:16 frame",
    ratioBox: "w-10 h-6 bg-emerald-500/20 border-emerald-400",
  },
  {
    id: "FILL_9_16",
    title: "Full Size in 9:16 Frame",
    subtitle: "1080×1920 · Edge-to-edge vertical fill crop",
    ratioBox: "w-6 h-10 bg-violet-500/40 border-violet-400",
  },
  {
    id: "INSTA_FB_4_5",
    title: "Instagram & Facebook (4:5)",
    subtitle: "1080×1350 · Optimal IG & FB Feed portrait",
    ratioBox: "w-7 h-9 bg-amber-500/30 border-amber-400",
  },
];

function fmtTime(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = (s % 60).toFixed(1).padStart(4, "0");
  return `${m}:${rem}`;
}

export const EditorPage: React.FC<EditorPageProps> = ({ clipId }) => {
  const [detail, setDetail] = useState<ClipDetail | null>(null);
  const [videoUrl, setVideoUrl] = useState<string>("");
  const [frameMode, setFrameMode] = useState<string>("BLUR_9_16");
  const [startTime, setStartTime] = useState<number>(0);
  const [endTime, setEndTime] = useState<number>(30);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!clipId) return;
    void fetchClipDetail(clipId).then(async (d) => {
      setDetail(d);
      const mapped = d.layout === "WIDE" ? "BLUR_9_16" : d.layout || "BLUR_9_16";
      setFrameMode(FRAME_MODES.some((m) => m.id === mapped) ? mapped : "BLUR_9_16");
      setStartTime(Number(d.start_time.toFixed(1)));
      setEndTime(Number(d.end_time.toFixed(1)));
      setVideoUrl(await getClipVideoUrl(clipId));
      setStatusMsg(null);
    });
  }, [clipId]);

  if (!clipId || !detail) {
    return (
      <div className="rounded-xl border border-studio-border bg-studio-card p-8 text-center text-sm text-zinc-400">
        Select a clip from the Clips Gallery to change its frame ratio or trim/extend its length.
      </div>
    );
  }

  const maxDuration = Math.max(detail.video_duration || 0, detail.end_time);

  const nudgeStart = (delta: number) => {
    setStartTime((prev) => {
      const next = Math.max(0, Math.min(endTime - 1.0, Number((prev + delta).toFixed(1))));
      return next;
    });
  };

  const nudgeEnd = (delta: number) => {
    setEndTime((prev) => {
      const upper = maxDuration > 0 ? maxDuration : prev + Math.max(0, delta) + 60;
      const next = Math.min(upper, Math.max(startTime + 1.0, Number((prev + delta).toFixed(1))));
      return next;
    });
  };

  const handleApplyRender = async () => {
    if (endTime <= startTime + 0.5) {
      setStatusMsg("End time must be at least 0.5s after start time.");
      return;
    }
    setBusy(true);
    setStatusMsg("Re-rendering clean clip (no captions, no hook)...");
    try {
      const res = await renderEditClip(detail.id, {
        frame_mode: frameMode,
        start_time: startTime,
        end_time: endTime,
      });
      setStartTime(res.start_time);
      setEndTime(res.end_time);
      setDetail((prev) =>
        prev
          ? { ...prev, layout: res.frame_mode, start_time: res.start_time, end_time: res.end_time }
          : prev
      );
      setVideoUrl(await getClipVideoUrl(detail.id));
      setStatusMsg("Clip updated and re-rendered.");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async () => {
    const res = await exportClip(detail.id);
    setStatusMsg(`Exported to ${res.exported_path}`);
  };

  const clipDuration = Math.max(0, endTime - startTime);
  const startPct = maxDuration > 0 ? Math.min(100, (startTime / maxDuration) * 100) : 0;
  const widthPct =
    maxDuration > 0 ? Math.max(1, Math.min(100 - startPct, (clipDuration / maxDuration) * 100)) : 100;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left: Live Clip Preview */}
      <div className="lg:col-span-4 rounded-2xl border border-studio-border bg-studio-card p-4 space-y-3">
        <div className="flex items-center justify-between text-xs text-zinc-400">
          <span>Clip Preview</span>
          <span className="font-mono text-zinc-200">{clipDuration.toFixed(1)}s</span>
        </div>
        <div className="aspect-[9/16] max-h-[520px] w-full overflow-hidden rounded-xl bg-black">
          {videoUrl && (
            <video key={videoUrl} src={videoUrl} controls className="h-full w-full object-contain" />
          )}
        </div>
        <div className="text-xs font-medium text-zinc-200 line-clamp-2">{detail.title}</div>
      </div>

      {/* Right: 5 Frame Ratio Modes + Manual Cut / Extend */}
      <div className="lg:col-span-8 space-y-5">
        {/* 5 Frame Ratio Options */}
        <section className="rounded-2xl border border-studio-border bg-studio-card p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold">Frame Ratio Mode</h2>
            <p className="text-xs text-zinc-400">
              Choose how this clip is framed (clean video only — no captions or hook text).
            </p>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {FRAME_MODES.map((m) => {
              const active = frameMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setFrameMode(m.id)}
                  className={`flex items-center gap-3.5 rounded-xl border p-3.5 text-left transition ${
                    active
                      ? "border-studio-accent bg-studio-accent/15 text-white"
                      : "border-studio-border bg-studio-panel text-zinc-300 hover:border-zinc-600"
                  }`}
                >
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-zinc-950/80">
                    <div className={`rounded-sm border-2 ${m.ratioBox}`} />
                  </div>
                  <div>
                    <div className="text-xs font-semibold">{m.title}</div>
                    <div className="text-[11px] text-zinc-400">{m.subtitle}</div>
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Manual Clip Cut & Extend */}
        <section className="rounded-2xl border border-studio-border bg-studio-card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold">Manual Trim &amp; Extend</h2>
              <p className="text-xs text-zinc-400">
                Cut shorter or extend earlier/later anywhere inside the full source video (0:00.0 –{" "}
                {fmtTime(maxDuration)}).
              </p>
            </div>
            <span className="rounded-lg bg-studio-panel px-2.5 py-1 text-xs font-semibold text-indigo-300">
              Length: {clipDuration.toFixed(1)}s
            </span>
          </div>

          {/* Visual source timeline bar */}
          <div className="space-y-1">
            <div className="relative h-3 w-full overflow-hidden rounded-full bg-zinc-900 border border-studio-border">
              <div
                className="absolute top-0 bottom-0 rounded-full bg-studio-accent"
                style={{ left: `${startPct}%`, width: `${widthPct}%` }}
              />
            </div>
            <div className="flex justify-between text-[11px] font-mono text-zinc-500">
              <span>0:00.0</span>
              <span className="text-indigo-300">
                {fmtTime(startTime)} → {fmtTime(endTime)}
              </span>
              <span>{fmtTime(maxDuration)}</span>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {/* Start Time */}
            <div className="rounded-xl border border-studio-border bg-studio-panel p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <label className="text-xs font-medium text-zinc-300">Start Time (seconds)</label>
                <span className="font-mono text-[11px] text-zinc-400">{fmtTime(startTime)}</span>
              </div>
              <input
                type="number"
                step={0.5}
                min={0}
                max={Math.max(0, endTime - 0.5)}
                value={startTime}
                onChange={(e) => setStartTime(Math.max(0, Number(e.target.value)))}
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm font-mono"
              />
              <div className="grid grid-cols-4 gap-1.5">
                {[-5, -1, 1, 5].map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => nudgeStart(d)}
                    className="rounded-md border border-studio-border bg-studio-bg py-1 text-[11px] font-medium text-zinc-300 hover:bg-zinc-800"
                  >
                    {d > 0 ? `+${d}s` : `${d}s`}
                  </button>
                ))}
              </div>
            </div>

            {/* End Time */}
            <div className="rounded-xl border border-studio-border bg-studio-panel p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <label className="text-xs font-medium text-zinc-300">End Time (seconds)</label>
                <span className="font-mono text-[11px] text-zinc-400">{fmtTime(endTime)}</span>
              </div>
              <input
                type="number"
                step={0.5}
                min={startTime + 0.5}
                max={maxDuration > 0 ? maxDuration : undefined}
                value={endTime}
                onChange={(e) => setEndTime(Math.max(startTime + 0.5, Number(e.target.value)))}
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm font-mono"
              />
              <div className="grid grid-cols-4 gap-1.5">
                {[-5, -1, 1, 5].map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => nudgeEnd(d)}
                    className="rounded-md border border-studio-border bg-studio-bg py-1 text-[11px] font-medium text-zinc-300 hover:bg-zinc-800"
                  >
                    {d > 0 ? `+${d}s` : `${d}s`}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Actions */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-studio-border bg-studio-card p-5">
          <div className="text-xs text-indigo-300">{statusMsg || "Ready to apply changes."}</div>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => void handleExport()}
              disabled={busy}
              className="inline-flex items-center gap-1.5 rounded-xl border border-studio-border bg-studio-panel px-4 py-2.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" /> Export
            </button>
            <button
              type="button"
              onClick={() => void handleApplyRender()}
              disabled={busy}
              className="inline-flex items-center gap-2 rounded-xl bg-studio-accent px-5 py-2.5 text-xs font-semibold text-white hover:bg-studio-accentHover disabled:opacity-50"
            >
              {busy ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
              Apply &amp; Re-render Clip
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
