import React, { useEffect, useState } from "react";
import { Copy, Download, ExternalLink, Loader2, Play, Scissors } from "lucide-react";
import {
  ClipRecord,
  duplicateClip,
  exportClip,
  fetchClips,
  getClipVideoUrl,
  materializeClip,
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
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${m}:${String(rem).padStart(2, "0")}`;
}

function extractYouTubeId(url?: string): string | null {
  if (!url) return null;
  const match = url.match(
    /(?:youtube\.com\/(?:watch\?.*v=|live\/|shorts\/|embed\/)|youtu\.be\/)([A-Za-z0-9_-]{11})/
  );
  return match ? match[1] : null;
}

export const ClipsGalleryPage: React.FC<ClipsGalleryPageProps> = ({
  onOpenEditor,
}) => {
  const [clips, setClips] = useState<ClipRecord[]>([]);
  const [videoUrls, setVideoUrls] = useState<Record<string, string>>({});
  const [previewingId, setPreviewingId] = useState<string | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    const items = await fetchClips();
    setClips(items);
    const urls: Record<string, string> = {};
    for (const c of items) {
      if (c.status === "ready" && c.output_path) {
        urls[c.id] = await getClipVideoUrl(c.id);
      }
    }
    setVideoUrls(urls);
  };

  useEffect(() => {
    void load();
  }, []);

  const handleMaterialize = async (clipId: string) => {
    setError(null);
    setNotice(null);
    setDownloadingId(clipId);
    try {
      await materializeClip(clipId);
      setPreviewingId(null);
      setNotice("Clip downloaded and rendered! Ready to edit or export.");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingId(null);
    }
  };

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
      {error && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-xs text-red-200">
          {error}
        </div>
      )}

      {clips.length === 0 ? (
        <div className="rounded-xl border border-studio-border bg-studio-card p-8 text-center text-sm text-zinc-400">
          No clips yet. Run a job to find hype moments.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {clips.map((clip) => {
            const isPending = clip.status !== "ready" || !clip.output_path;
            const ytId = extractYouTubeId(clip.source_uri);
            const startInt = Math.max(0, Math.floor(clip.start_time));
            const endInt = Math.max(startInt + 1, Math.ceil(clip.end_time));
            const ytWatchUrl = ytId
              ? `https://www.youtube.com/watch?v=${ytId}&t=${startInt}s`
              : clip.source_uri || "";
            const isDownloading = downloadingId === clip.id;

            return (
              <div
                key={clip.id}
                className="flex flex-col overflow-hidden rounded-2xl border border-studio-border bg-studio-card"
              >
                <div className="relative aspect-[9/16] max-h-80 w-full bg-black">
                  {!isPending && videoUrls[clip.id] ? (
                    <video
                      src={videoUrls[clip.id]}
                      controls
                      preload="metadata"
                      className="h-full w-full object-contain"
                    />
                  ) : ytId && previewingId === clip.id ? (
                    <iframe
                      src={`https://www.youtube-nocookie.com/embed/${ytId}?start=${startInt}&end=${endInt}&autoplay=1&rel=0`}
                      title={clip.title}
                      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                      allowFullScreen
                      className="h-full w-full border-0"
                    />
                  ) : (
                    <div className="relative flex h-full w-full flex-col items-center justify-center bg-zinc-950">
                      {ytId && (
                        <img
                          src={`https://i.ytimg.com/vi/${ytId}/hqdefault.jpg`}
                          alt={clip.title}
                          className="absolute inset-0 h-full w-full object-cover opacity-45"
                        />
                      )}
                      <button
                        onClick={() => setPreviewingId(clip.id)}
                        disabled={!ytId}
                        className="relative z-10 inline-flex items-center gap-2 rounded-full bg-white/95 px-4 py-2 text-xs font-semibold text-zinc-950 shadow-lg hover:bg-white disabled:opacity-50"
                      >
                        <Play className="h-3.5 w-3.5 fill-current" />
                        Preview ({fmtTime(clip.start_time)})
                      </button>
                      <span className="relative z-10 mt-2 rounded-md bg-black/70 px-2 py-0.5 text-[10px] text-zinc-300">
                        Not downloaded yet · 0 MB used
                      </span>
                    </div>
                  )}

                  <span className="pointer-events-none absolute right-2.5 top-2.5 rounded-full bg-emerald-500/90 px-2.5 py-0.5 text-xs font-bold text-zinc-950">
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

                  {isPending ? (
                    <div className="flex items-center gap-2 pt-2">
                      <button
                        onClick={() => void handleMaterialize(clip.id)}
                        disabled={downloadingId !== null}
                        className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-studio-accent px-3 py-2 text-xs font-medium text-white hover:bg-studio-accentHover disabled:opacity-50"
                      >
                        {isDownloading ? (
                          <>
                            <Loader2 className="h-3.5 w-3.5 animate-spin" /> Downloading slice...
                          </>
                        ) : (
                          <>
                            <Download className="h-3.5 w-3.5" /> Download & Render
                          </>
                        )}
                      </button>
                      {ytWatchUrl && (
                        <a
                          href={ytWatchUrl}
                          target="_blank"
                          rel="noreferrer"
                          title="Open at this timestamp on YouTube"
                          className="inline-flex items-center justify-center rounded-lg border border-studio-border bg-studio-panel p-2 text-zinc-300 hover:bg-zinc-800"
                        >
                          <ExternalLink className="h-3.5 w-3.5" />
                        </a>
                      )}
                    </div>
                  ) : (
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
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
