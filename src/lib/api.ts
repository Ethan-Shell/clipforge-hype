import { invoke } from "@tauri-apps/api/core";

export interface BackendConfig {
  baseUrl: string;
  token: string;
  port: number;
}

export interface BinaryStatus {
  available: boolean;
  path: string | null;
}

export interface HealthResponse {
  status: string;
  version: string;
  uptime_sec: number;
  host: string;
  data_dir: string;
  database: { ok: boolean; path: string; counts: Record<string, number> };
  binaries: { ffmpeg: BinaryStatus; ffprobe: BinaryStatus; yt_dlp: BinaryStatus };
  keychain_available: boolean;
  hardware_badge: string;
}

export interface HardwareProfile {
  os_name: string;
  arch: string;
  cpu_cores: number;
  ram_total_gb: number;
  ram_available_gb: number;
  gpu_vendor: string;
  gpu_name: string | null;
  cuda_available: boolean;
  apple_silicon: boolean;
  available_encoders: string[];
  selected_encoder: string;
  whisper_backend: string;
  whisper_device: string;
  whisper_compute_type: string;
  recommended_whisper_model: string;
  low_ram_mode: boolean;
  sequential_execution: boolean;
  badge_label: string;
}

export interface JobRecord {
  id: string;
  project_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: string;
  progress: number;
  eta_sec: number | null;
  config: Record<string, unknown>;
  logs: string[];
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface ClipRecord {
  id: string;
  project_id: string;
  job_id?: string;
  title: string;
  hook_text: string;
  virality_score: number;
  reason?: string;
  start_time: number;
  end_time: number;
  suggested_tags?: string[];
  layout: string;
  caption_preset: string;
  output_path: string;
  status: string;
  output_path: string;
  status: string;
  source_type?: string;
  source_uri?: string;
}

export interface WordItem {
  word: string;
  start: number;
  end: number;
  confidence: number;
}

export interface ClipDetail extends ClipRecord {
  source_width: number;
  source_height: number;
  video_duration: number;
  words: WordItem[];
  scenes: { scene_index: number; start_time: number; end_time: number; layout: string }[];
}

export interface ModelItem {
  id: string;
  name: string;
  kind: "whisper" | "onnx";
  size_mb: number;
  description: string;
  installed: boolean;
  status: string;
  progress: number;
  error?: string | null;
}

let cachedConfig: BackendConfig | null = null;

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function getBackendConfig(): Promise<BackendConfig> {
  if (cachedConfig) return cachedConfig;
  if (isTauriRuntime()) {
    cachedConfig = await invoke<BackendConfig>("get_backend_config");
    return cachedConfig;
  }
  const baseUrl =
    (import.meta.env.VITE_API_URL as string | undefined) || "http://127.0.0.1:8765";
  const token =
    (import.meta.env.VITE_SESSION_TOKEN as string | undefined) || "dev-local-token";
  cachedConfig = { baseUrl, token, port: Number(new URL(baseUrl).port) || 8765 };
  return cachedConfig;
}

export async function saveSecret(key: string, value: string): Promise<void> {
  if (isTauriRuntime()) {
    await invoke("save_secret", { key, value });
    return;
  }
  localStorage.setItem(`clipforge_dev_${key}`, value);
}

export async function getSecret(key: string): Promise<string> {
  if (isTauriRuntime()) {
    return (await invoke<string | null>("get_secret", { key })) || "";
  }
  return localStorage.getItem(`clipforge_dev_${key}`) || "";
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const cfg = await getBackendConfig();
  let lastErr: unknown;
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      const res = await fetch(`${cfg.baseUrl}${path}`, {
        ...init,
        headers: {
          "Content-Type": "application/json",
          "X-ClipForge-Token": cfg.token,
          ...(init?.headers || {}),
        },
      });
      if (!res.ok) {
        const detail = await res.text();
        throw new Error(`API ${res.status}: ${detail}`);
      }
      return (await res.json()) as T;
    } catch (err) {
      lastErr = err;
      const isNetworkErr = err instanceof TypeError;
      if (!isNetworkErr || attempt === 3) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, 600 * (attempt + 1)));
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

export const fetchHealth = () => apiFetch<HealthResponse>("/api/health");
export const fetchHardware = (refresh = false) =>
  apiFetch<HardwareProfile>(`/api/hardware${refresh ? "?refresh=true" : ""}`);

export const createJob = (payload: Record<string, unknown>) =>
  apiFetch<JobRecord>("/api/jobs", { method: "POST", body: JSON.stringify(payload) });
export const fetchJobs = () => apiFetch<JobRecord[]>("/api/jobs");
export const cancelJob = (jobId: string) =>
  apiFetch<{ cancelled: boolean }>(`/api/jobs/${jobId}/cancel`, { method: "POST" });

export async function subscribeJobEvents(
  jobId: string,
  onUpdate: (job: JobRecord) => void
): Promise<() => void> {
  const cfg = await getBackendConfig();
  const url = `${cfg.baseUrl}/api/jobs/${jobId}/events?token=${encodeURIComponent(cfg.token)}`;
  const es = new EventSource(url);
  es.onmessage = (ev) => {
    try {
      onUpdate(JSON.parse(ev.data) as JobRecord);
    } catch {
      // ignore keepalive
    }
  };
  return () => es.close();
}

export const fetchClips = () => apiFetch<ClipRecord[]>("/api/clips");
export const fetchClipDetail = (clipId: string) => apiFetch<ClipDetail>(`/api/clips/${clipId}`);
export const materializeClip = (clipId: string) =>
  apiFetch<{ id: string; status: string; output_path: string }>(`/api/clips/${clipId}/materialize`, {
    method: "POST",
  });
export const exportClip = (clipId: string) =>
  apiFetch<{ exported_path: string }>(`/api/clips/${clipId}/export`, { method: "POST" });
export const duplicateClip = (clipId: string) =>
  apiFetch<{ id: string }>(`/api/clips/${clipId}/duplicate`, { method: "POST" });
export const restyleClip = (clipId: string, body: Record<string, unknown>) =>
  apiFetch<Record<string, unknown>>(`/api/clips/${clipId}/restyle`, {
    method: "POST",
    body: JSON.stringify(body),
  });
export const recutClip = (clipId: string, body: Record<string, unknown>) =>
  apiFetch<Record<string, unknown>>(`/api/clips/${clipId}/recut`, {
    method: "POST",
    body: JSON.stringify(body),
  });
export const renderEditClip = (
  clipId: string,
  body: { frame_mode: string; start_time: number; end_time: number }
) =>
  apiFetch<{ id: string; frame_mode: string; start_time: number; end_time: number; output_path: string }>(
    `/api/clips/${clipId}/render-edit`,
    { method: "POST", body: JSON.stringify(body) }
  );
export const reframeClipScenes = (clipId: string, body: Record<string, unknown>) =>
  apiFetch<Record<string, unknown>>(`/api/clips/${clipId}/reframe-scenes`, {
    method: "POST",
    body: JSON.stringify(body),
  });

export async function getClipVideoUrl(clipId: string): Promise<string> {
  const cfg = await getBackendConfig();
  return `${cfg.baseUrl}/api/clips/${clipId}/video?token=${encodeURIComponent(cfg.token)}&t=${Date.now()}`;
}

export const fetchModels = () => apiFetch<ModelItem[]>("/api/models");
export const startModelDownload = (modelId: string) =>
  apiFetch<Record<string, unknown>>(`/api/models/${modelId}/download`, { method: "POST" });
export const deleteModel = (modelId: string) =>
  apiFetch<{ deleted: boolean }>(`/api/models/${modelId}`, { method: "DELETE" });

export const fetchSettings = () => apiFetch<Record<string, unknown>>("/api/settings");
export const saveSettings = (values: Record<string, unknown>) =>
  apiFetch<{ ok: boolean }>("/api/settings", { method: "PUT", body: JSON.stringify({ values }) });
export const testConnection = (provider: string, api_key: string, base_url = "") =>
  apiFetch<{ ok: boolean; message: string }>("/api/settings/test-connection", {
    method: "POST",
    body: JSON.stringify({ provider, api_key, base_url }),
  });
export const clearCache = () =>
  apiFetch<{ cleared_items: number }>("/api/settings/cache/clear", { method: "POST" });
export const updateYtDlp = () =>
  apiFetch<{ ok: boolean; message: string }>("/api/settings/ytdlp/update", { method: "POST" });

export const generateYouTubeMetadata = () =>
  apiFetch<{ seo_titles: string[]; chapters: string[]; description: string; tags: string[] }>(
    "/api/studio/youtube-metadata",
    { method: "POST" }
  );
export const submitDub = (clip_id: string, target_language: string, api_key: string) =>
  apiFetch<Record<string, unknown>>("/api/studio/dub", {
    method: "POST",
    body: JSON.stringify({ clip_id, target_language, api_key }),
  });
export const generateAiShort = (prompt: string, api_key: string, duration = "5") =>
  apiFetch<Record<string, unknown>>("/api/studio/ai-short", {
    method: "POST",
    body: JSON.stringify({ prompt, api_key, aspect_ratio: "9:16", duration }),
  });
export const publishClip = (
  clip_id: string,
  platforms: string[],
  api_key: string,
  title?: string
) =>
  apiFetch<Record<string, unknown>>("/api/studio/publish", {
    method: "POST",
    body: JSON.stringify({ clip_id, platforms, api_key, title }),
  });
