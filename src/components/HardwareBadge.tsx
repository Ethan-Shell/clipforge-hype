import React from "react";
import { Cpu, Zap } from "lucide-react";

interface HardwareBadgeProps {
  label: string;
  lowRamMode?: boolean;
}

export const HardwareBadge: React.FC<HardwareBadgeProps> = ({ label, lowRamMode }) => {
  const isAccelerated = !label.toLowerCase().includes("cpu");
  return (
    <div className="inline-flex items-center gap-2 rounded-full border border-studio-border bg-studio-card px-3 py-1 text-xs font-medium">
      {isAccelerated ? (
        <Zap className="h-3.5 w-3.5 text-emerald-400" />
      ) : (
        <Cpu className="h-3.5 w-3.5 text-amber-400" />
      )}
      <span className={isAccelerated ? "text-emerald-300" : "text-amber-300"}>
        {label}
      </span>
      {lowRamMode && (
        <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">
          Low-RAM Safe
        </span>
      )}
    </div>
  );
};
