import React, { useEffect, useState } from "react";
import { Copy, Download, Scissors } from "lucide-react";
import {
  ClipRecord,
  duplicateClip,
  exportClip,
  fetchClips,
  getClipVideoUrl,
} from "../lib/api";

interface ClipsGalleryPageProps {
  onOpenEditor: (clipId: string) => void;
}

const FRAME_LABELS: Record<string, string> = {
  BLUR_9_16: "9:16 Blur",
  WIDE: "9:16 Blur",
  BLANK_9_16: "9:16 Blank",
  ORIGINAL: "Original Ratio",
  FILL_9_16: "9:16 Full Fill",
  INSTA_FB_4_5: "Insta/FB 4:5",
};

function fmtTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

export const ClipsGalleryPage: React.FC<ClipsGalleryPageProps> = ({
  onOpenEditor,
}) => {
  const [clips, setClips] = useState<ClipRecord[]>([]);
  const [videoUrls, setVideoUrls] = useState<Record<string, string>>({});
  const [notice, setNotice] = useState<string | null>(null);

  const load = async () => {
    const items = await fetchClips();
    setClips(items);
    const urls: Record<string, string> = {};
    for (const c of items) {
      urls[c.id] = await getClipVideoUrl(c.id);
    }
    setVideoUrls(urls);
  };

  useEffect(() => {
    void load();
  }, []);

  const handleExport = async (clipId: string) => {
    const res = await exportClip(clipId);
    setNotice(`Exported to ${res.exported_path}`);
  };

  const handleDuplicate = async (clipId: string) => {
    await duplicateClip(clipId);
    setNotice("Clip duplicated.");
    await load();
  };

  return (
    <div className="space-y-4">
      {notice && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          {notice}
        </div>
      )}

      {clips.length === 0 ? (
        <div className="rounded-xl border border-studio-border bg-studio-card p-8 text-center text-sm text-zinc-400">
          No rendered clips yet. Run a job to generate clean music-event hype clips.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {clips.map((clip) => (
            <div
              key={clip.id}
              className="flex flex-col overflow-hidden rounded-2xl border border-studio-border bg-studio-card"
            >
              <div className="relative aspect-[9/16] max-h-80 w-full bg-black">
                {videoUrls[clip.id] && (
                  <video
                    src={videoUrls[clip.id]}
                    controls
                    preload="metadata"
                    className="h-full w-full object-contain"
                  />
                )}
                <span className="absolute right-2.5 top-2.5 rounded-full bg-emerald-500/90 px-2.5 py-0.5 text-xs font-bold text-zinc-950">
                  {clip.virality_score}/100
                </span>
              </div>

              <div className="flex flex-1 flex-col justify-between p-4 space-y-3">
                <div>
                  <h3 className="text-sm font-semibold text-zinc-100 line-clamp-2">
                    {clip.title}
                  </h3>
                  <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] text-zinc-400">
                    <span>{FRAME_LABELS[clip.layout] || clip.layout}</span>
                    <span>·</span>
                    <span>
                      {fmtTime(clip.start_time)} – {fmtTime(clip.end_time)}
                    </span>
                    <span>·</span>
                    <span>{(clip.end_time - clip.start_time).toFixed(1)}s</span>
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-2 pt-2">
                  <button
                    onClick={() => onOpenEditor(clip.id)}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-studio-accent px-3 py-1.5 text-xs font-medium text-white hover:bg-studio-accentHover"
                  >
                    <Scissors className="h-3.5 w-3.5" /> Edit
                  </button>
                  <button
                    onClick={() => void handleExport(clip.id)}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-studio-border bg-studio-panel px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800"
                  >
                    <Download className="h-3.5 w-3.5" /> Export
                  </button>
                  <button
                    onClick={() => void handleDuplicate(clip.id)}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-studio-border bg-studio-panel px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
                  >
                    <Copy className="h-3.5 w-3.5" /> Copy
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
