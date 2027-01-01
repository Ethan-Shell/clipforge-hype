import React, { useEffect, useState } from "react";
import {
  clearCache,
  fetchSettings,
  getSecret,
  saveSecret,
  saveSettings,
  testConnection,
  updateYtDlp,
} from "../lib/api";

export const SettingsPage: React.FC = () => {
  const [storageDir, setStorageDir] = useState("");
  const [geminiKey, setGeminiKey] = useState("");
  const [llmBaseUrl, setLlmBaseUrl] = useState("");
  const [llmModel, setLlmModel] = useState("");
  const [llmApiKey, setLlmApiKey] = useState("");
  const [testResults, setTestResults] = useState<Record<string, string>>({});
  const [notice, setNotice] = useState<string | null>(null);

  const loadAll = async () => {
    const s = await fetchSettings();
    setStorageDir(String(s.storage_dir || ""));
    setLlmBaseUrl(String(s.llm_base_url || ""));
    setLlmModel(String(s.llm_model || ""));
    setGeminiKey(await getSecret("gemini_api_key"));
    setLlmApiKey(await getSecret("llm_api_key"));
  };

  useEffect(() => {
    void loadAll();
  }, []);

  const handleTest = async (provider: string, key: string, url = "") => {
    const res = await testConnection(provider, key, url);
    setTestResults((prev) => ({
      ...prev,
      [provider]: `${res.ok ? "OK" : "Failed"}: ${res.message}`,
    }));
  };

  const handleSave = async () => {
    await Promise.all([
      saveSecret("gemini_api_key", geminiKey.trim()),
      saveSecret("llm_api_key", llmApiKey.trim()),
      saveSettings({
        llm_base_url: llmBaseUrl.trim(),
        llm_model: llmModel.trim(),
      }),
    ]);
    setNotice("Settings saved securely.");
  };

  return (
    <div className="space-y-6 max-w-3xl">
      {/* AI Provider (Gemini or Free OpenAI-Compatible API) */}
      <section className="rounded-2xl border border-studio-border bg-studio-card p-6 space-y-5">
        <div>
          <h2 className="text-sm font-semibold">AI Hype Scoring Provider</h2>
          <p className="text-xs text-zinc-400">
            Use a free Google Gemini API key, or any free OpenAI-compatible API (Groq, OpenRouter, Ollama).
            If left blank, ClipForge still detects beat drops and hype peaks locally.
          </p>
        </div>

        <div className="space-y-1.5">
          <label className="text-xs text-zinc-300">Google Gemini API Key (Recommended)</label>
          <div className="flex gap-2">
            <input
              type="password"
              value={geminiKey}
              onChange={(e) => setGeminiKey(e.target.value)}
              placeholder="AIza..."
              className="flex-1 rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs"
            />
            <button
              onClick={() => void handleTest("gemini", geminiKey.trim())}
              className="rounded-lg border border-studio-border bg-studio-panel px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-800"
            >
              Test Connection
            </button>
          </div>
          {testResults.gemini && (
            <div className="text-[11px] text-indigo-300">{testResults.gemini}</div>
          )}
        </div>

        <div className="space-y-3 border-t border-studio-border pt-4">
          <div className="text-xs font-medium text-zinc-300">
            Optional: Any Free OpenAI-Compatible AI API (Groq / OpenRouter / Local)
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="space-y-1">
              <label className="text-[11px] text-zinc-400">Base URL</label>
              <input
                type="text"
                value={llmBaseUrl}
                onChange={(e) => setLlmBaseUrl(e.target.value)}
                placeholder="https://api.groq.com/openai/v1"
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs"
              />
            </div>
            <div className="space-y-1">
              <label className="text-[11px] text-zinc-400">Model Name</label>
              <input
                type="text"
                value={llmModel}
                onChange={(e) => setLlmModel(e.target.value)}
                placeholder="llama-3.3-70b-versatile"
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs"
              />
            </div>
          </div>
          <div className="space-y-1">
            <label className="text-[11px] text-zinc-400">API Key</label>
            <div className="flex gap-2">
              <input
                type="password"
                value={llmApiKey}
                onChange={(e) => setLlmApiKey(e.target.value)}
                placeholder="gsk_... or sk-or-..."
                className="flex-1 rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs"
              />
              <button
                onClick={() => void handleTest("local_llm", llmApiKey.trim(), llmBaseUrl.trim())}
                className="rounded-lg border border-studio-border bg-studio-panel px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-800"
              >
                Test Connection
              </button>
            </div>
          </div>
          {testResults.local_llm && (
            <div className="text-[11px] text-indigo-300">{testResults.local_llm}</div>
          )}
        </div>

        <button
          onClick={() => void handleSave()}
          className="rounded-lg bg-studio-accent px-4 py-2 text-xs font-semibold text-white hover:bg-studio-accentHover"
        >
          Save Settings
        </button>
      </section>

      {/* Storage & Maintenance */}
      <section className="rounded-2xl border border-studio-border bg-studio-card p-6 space-y-3">
        <h2 className="text-sm font-semibold">App Data & Maintenance</h2>
        <div className="text-xs text-zinc-400">
          App Folder: <span className="font-mono text-zinc-200">{storageDir}</span>
        </div>
        <div className="flex gap-3 pt-1">
          <button
            onClick={() =>
              void clearCache().then((r) =>
                setNotice(`Cleared ${r.cleared_items} cached items.`)
              )
            }
            className="rounded-lg border border-studio-border bg-studio-panel px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-800"
          >
            Clear Render Cache
          </button>
          <button
            onClick={() =>
              void updateYtDlp().then((r) => setNotice(r.message))
            }
            className="rounded-lg border border-studio-border bg-studio-panel px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-800"
          >
            Update yt-dlp
          </button>
        </div>
        {notice && <div className="text-xs text-emerald-300">{notice}</div>}
      </section>
    </div>
  );
};
