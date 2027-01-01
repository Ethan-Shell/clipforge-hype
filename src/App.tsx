import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Film,
  FolderKanban,
  RefreshCw,
  Scissors,
  Settings,
} from "lucide-react";
import { HardwareBadge } from "./components/HardwareBadge";
import {
  fetchHardware,
  fetchHealth,
  HardwareProfile,
  HealthResponse,
} from "./lib/api";
import { ClipsGalleryPage } from "./pages/ClipsGalleryPage";
import { EditorPage } from "./pages/EditorPage";
import { HomePage } from "./pages/HomePage";
import { JobsPage } from "./pages/JobsPage";
import { SettingsPage } from "./pages/SettingsPage";

type NavTab = "home" | "jobs" | "clips" | "editor" | "settings";

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("home");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [selectedClipId, setSelectedClipId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const loadDiagnostics = useCallback(async (refreshHardware = false) => {
    setLoading(true);
    try {
      const [h, hw] = await Promise.all([
        fetchHealth(),
        fetchHardware(refreshHardware),
      ]);
      setHealth(h);
      setHardware(hw);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDiagnostics(false);
  }, [loadDiagnostics]);

  const navItems: { id: NavTab; label: string; icon: React.ReactNode }[] = [
    { id: "home", label: "New Project", icon: <Film className="h-4 w-4" /> },
    { id: "jobs", label: "Job Queue", icon: <Activity className="h-4 w-4" /> },
    { id: "clips", label: "Clips Gallery", icon: <FolderKanban className="h-4 w-4" /> },
    { id: "editor", label: "Reframe Editor", icon: <Scissors className="h-4 w-4" /> },
    { id: "settings", label: "Settings", icon: <Settings className="h-4 w-4" /> },
  ];

  const titles: Record<NavTab, string> = {
    home: "New Project",
    jobs: "Job Queue & Live Progress",
    clips: "Clips Gallery",
    editor: "Clip & Reframe Editor",
    settings: "Settings",
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-studio-bg text-zinc-100">
      <aside className="flex w-60 flex-col border-r border-studio-border bg-studio-panel p-4">
        <div className="mb-6 flex items-center gap-2.5 px-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-studio-accent font-bold text-white">
            CF
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight">ClipForge</div>
            <div className="text-[11px] text-zinc-400">Music Hype Clipper</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1">
          {navItems.map((item) => (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm transition ${
                activeTab === item.id
                  ? "bg-studio-accent/15 text-indigo-300 font-medium"
                  : "text-zinc-400 hover:bg-studio-card hover:text-zinc-200"
              }`}
            >
              {item.icon}
              {item.label}
            </button>
          ))}
        </nav>

        <div className="border-t border-studio-border pt-3 text-xs text-zinc-500">
          Sidecar:{" "}
          <span className={health ? "text-emerald-400" : "text-rose-400"}>
            {health ? `Connected (${health.host})` : "Offline"}
          </span>
        </div>
      </aside>

      <main className="flex flex-1 flex-col overflow-y-auto">
        <header className="flex items-center justify-between border-b border-studio-border px-6 py-4">
          <h1 className="text-lg font-semibold">{titles[activeTab]}</h1>
          <div className="flex items-center gap-3">
            {hardware && (
              <HardwareBadge
                label={hardware.badge_label}
                lowRamMode={hardware.low_ram_mode}
              />
            )}
            <button
              onClick={() => void loadDiagnostics(true)}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-card px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Re-probe
            </button>
          </div>
        </header>

        <div className="p-6">
          {activeTab === "home" && (
            <HomePage
              onJobCreated={(id) => {
                setActiveJobId(id);
                setActiveTab("jobs");
              }}
            />
          )}
          {activeTab === "jobs" && (
            <JobsPage
              activeJobId={activeJobId}
              onOpenClips={() => setActiveTab("clips")}
            />
          )}
          {activeTab === "clips" && (
            <ClipsGalleryPage
              onOpenEditor={(cid) => {
                setSelectedClipId(cid);
                setActiveTab("editor");
              }}
            />
          )}
          {activeTab === "editor" && <EditorPage clipId={selectedClipId} />}
          {activeTab === "settings" && <SettingsPage />}
        </div>
      </main>
    </div>
  );
}
