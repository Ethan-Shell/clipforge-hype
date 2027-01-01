import React, { useEffect, useState } from "react";
import { ChevronDown, ChevronRight, StopCircle } from "lucide-react";
import { cancelJob, fetchJobs, JobRecord, subscribeJobEvents } from "../lib/api";

const PIPELINE_STAGES = [
  { id: "ingest", label: "Ingest" },
  { id: "transcribe", label: "Transcribe" },
  { id: "scenes", label: "Scenes" },
  { id: "moments", label: "AI Scoring" },
  { id: "reframe", label: "Reframing" },
  { id: "captions", label: "Captions" },
];

interface JobsPageProps {
  activeJobId: string | null;
  onOpenClips: () => void;
}

export const JobsPage: React.FC<JobsPageProps> = ({ activeJobId, onOpenClips }) => {
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [expandedLogs, setExpandedLogs] = useState<Record<string, boolean>>({});

  useEffect(() => {
    void fetchJobs().then(setJobs);
  }, []);

  useEffect(() => {
    if (!activeJobId) return;
    let cleanup: (() => void) | undefined;
    void subscribeJobEvents(activeJobId, (updated) => {
      setJobs((prev) => {
        const idx = prev.findIndex((j) => j.id === updated.id);
        if (idx === -1) return [updated, ...prev];
        const next = [...prev];
        next[idx] = updated;
        return next;
      });
    }).then((fn) => {
      cleanup = fn;
    });
    return () => {
      if (cleanup) cleanup();
    };
  }, [activeJobId]);

  return (
    <div className="space-y-4">
      {jobs.length === 0 && (
        <div className="rounded-xl border border-studio-border bg-studio-card p-8 text-center text-sm text-zinc-400">
          No jobs yet. Start a new project from the Home tab.
        </div>
      )}

      {jobs.map((job) => {
        const stageIdx = PIPELINE_STAGES.findIndex((s) => s.id === job.stage);
        const showLogs = !!expandedLogs[job.id];
        return (
          <div key={job.id} className="rounded-xl border border-studio-border bg-studio-card p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-sm font-semibold text-zinc-100">
                  Job #{job.id} · <span className="uppercase text-indigo-300">{job.status}</span>
                </div>
                <div className="text-xs text-zinc-400">
                  Progress: {job.progress}% {job.eta_sec != null ? `· ETA ~${job.eta_sec}s` : ""}
                </div>
              </div>
              <div className="flex items-center gap-2">
                {job.status === "running" && (
                  <button
                    onClick={() => void cancelJob(job.id)}
                    className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs text-rose-300 hover:bg-rose-500/20"
                  >
                    <StopCircle className="h-3.5 w-3.5" /> Cancel
                  </button>
                )}
                {job.status === "completed" && (
                  <button
                    onClick={onOpenClips}
                    className="rounded-lg bg-studio-accent px-3 py-1.5 text-xs font-medium text-white hover:bg-studio-accentHover"
                  >
                    View Clips
                  </button>
                )}
              </div>
            </div>

            {/* Stage-by-stage bar */}
            <div className="grid grid-cols-6 gap-2">
              {PIPELINE_STAGES.map((st, idx) => {
                const done = job.status === "completed" || idx < stageIdx;
                const current = job.status === "running" && idx === stageIdx;
                return (
                  <div
                    key={st.id}
                    className={`rounded-lg border px-2 py-1.5 text-center text-[11px] font-medium ${
                      done
                        ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                        : current
                        ? "border-indigo-500/60 bg-indigo-500/20 text-indigo-200 animate-pulse"
                        : "border-studio-border bg-studio-panel text-zinc-500"
                    }`}
                  >
                    {st.label}
                  </div>
                );
              })}
            </div>

            <div className="h-2 w-full overflow-hidden rounded-full bg-studio-bg">
              <div
                className="h-full bg-studio-accent transition-all duration-300"
                style={{ width: `${Math.min(100, Math.max(0, job.progress))}%` }}
              />
            </div>

            {job.error_message && (
              <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-300">
                {job.error_message}
              </div>
            )}

            <button
              onClick={() =>
                setExpandedLogs((prev) => ({ ...prev, [job.id]: !prev[job.id] }))
              }
              className="inline-flex items-center gap-1 text-xs text-zinc-400 hover:text-zinc-200"
            >
              {showLogs ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
              Live Logs ({job.logs.length})
            </button>
            {showLogs && (
              <pre className="max-h-44 overflow-y-auto rounded-lg bg-studio-bg p-3 font-mono text-[11px] text-zinc-300">
                {job.logs.join("\n") || "Waiting for logs..."}
              </pre>
            )}
          </div>
        );
      })}
    </div>
  );
};
