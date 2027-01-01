import React, { useState } from "react";
import { Link2, Sparkles, Upload } from "lucide-react";
import { createJob, fetchSettings, getSecret } from "../lib/api";

interface HomePageProps {
  onJobCreated: (jobId: string) => void;
}

export const FRAME_RATIO_OPTIONS = [
  { value: "BLUR_9_16", label: "9:16 with Blur (1080×1920)" },
  { value: "BLANK_9_16", label: "9:16 with Blank / Black Bars (1080×1920)" },
  { value: "ORIGINAL", label: "Full Size — Original Ratio (16:9 / 9:16)" },
  { value: "FILL_9_16", label: "Full Size in 9:16 Frame (Center Fill)" },
  { value: "INSTA_FB_4_5", label: "Instagram & Facebook Feed (4:5 · 1080×1350)" },
];

export const HomePage: React.FC<HomePageProps> = ({ onJobCreated }) => {
  const [sourceType, setSourceType] = useState<"url" | "file">("url");
  const [sourceUri, setSourceUri] = useState("");
  const [maxClips, setMaxClips] = useState(5);
  const [minDuration, setMinDuration] = useState(15);
  const [maxDuration, setMaxDuration] = useState(60);
  const [frameMode, setFrameMode] = useState("BLUR_9_16");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sourceUri.trim()) return;
    setSubmitting(true);
    setError(null);
    try {
      const [geminiKey, llmApiKey, settings] = await Promise.all([
        getSecret("gemini_api_key"),
        getSecret("llm_api_key"),
        fetchSettings().catch(() => ({} as Record<string, unknown>)),
      ]);
      const llmBaseUrl = String(settings.llm_base_url || "").trim();
      const llmModel = String(settings.llm_model || "").trim();

      const job = await createJob({
        source_type: sourceType,
        source_uri: sourceUri.trim(),
        min_clips: Math.min(3, maxClips),
        max_clips: maxClips,
        min_duration: minDuration,
        max_duration: maxDuration,
        language: null,
        caption_preset: "none",
        layout_override: frameMode,
        mask_bottom_subtitles: false,
        skip_transcription: true,
        gemini_api_key: geminiKey || null,
        llm_base_url: llmBaseUrl || null,
        llm_model: llmModel || null,
        llm_api_key: llmApiKey || null,
      });
      onJobCreated(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="rounded-2xl border border-studio-border bg-studio-card p-6 space-y-5">
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setSourceType("url")}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-medium ${
              sourceType === "url"
                ? "bg-studio-accent text-white"
                : "bg-studio-panel text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Link2 className="h-3.5 w-3.5" /> Paste Video URL
          </button>
          <button
            type="button"
            onClick={() => setSourceType("file")}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-medium ${
              sourceType === "file"
                ? "bg-studio-accent text-white"
                : "bg-studio-panel text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Upload className="h-3.5 w-3.5" /> Local Video Path
          </button>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">
              {sourceType === "url"
                ? "Music Event / Concert / DJ Set Video URL"
                : "Local File Path (.mp4, .mov, .mkv, .webm)"}
            </label>
            <input
              type="text"
              value={sourceUri}
              onChange={(e) => setSourceUri(e.target.value)}
              placeholder={
                sourceType === "url"
                  ? "https://www.youtube.com/watch?v=..."
                  : "C:\\Videos\\concert.mp4"
              }
              className="w-full rounded-xl border border-studio-border bg-studio-bg px-4 py-3 text-sm text-zinc-100 placeholder-zinc-500 focus:border-studio-accent focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-3 gap-4">
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Max Clips</label>
              <input
                type="number"
                min={1}
                max={15}
                value={maxClips}
                onChange={(e) => setMaxClips(Number(e.target.value))}
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Min Sec</label>
              <input
                type="number"
                min={5}
                max={180}
                value={minDuration}
                onChange={(e) => setMinDuration(Number(e.target.value))}
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Max Sec</label>
              <input
                type="number"
                min={10}
                max={180}
                value={maxDuration}
                onChange={(e) => setMaxDuration(Number(e.target.value))}
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm"
              />
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs text-zinc-400">Default Frame Ratio Mode</label>
            <select
              value={frameMode}
              onChange={(e) => setFrameMode(e.target.value)}
              className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2.5 text-sm"
            >
              {FRAME_RATIO_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={submitting || !sourceUri.trim()}
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-studio-accent px-5 py-3 text-sm font-semibold text-white hover:bg-studio-accentHover disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" />
            {submitting ? "Starting Hype Detection..." : "Generate Clean Hype Clips"}
          </button>
        </form>
      </div>
    </div>
  );
};
