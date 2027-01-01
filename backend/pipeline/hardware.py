"""Cross-platform hardware probe and adaptive execution profile selector."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

from backend.security import subprocess_no_window_kwargs, validate_subprocess_args


@dataclass
class HardwareProfile:
    """Detected hardware capabilities and recommended execution parameters."""

    os_name: str
    arch: str
    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    gpu_vendor: str
    gpu_name: str | None
    cuda_available: bool
    apple_silicon: bool
    available_encoders: list[str]
    selected_encoder: str
    whisper_backend: str
    whisper_device: str
    whisper_compute_type: str
    recommended_whisper_model: str
    low_ram_mode: bool
    sequential_execution: bool
    badge_label: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_memory_gb() -> tuple[float, float]:
    """Return (total_gb, available_gb) cross-platform without third-party dependencies."""
    system = platform.system()
    try:
        if system == "Linux":
            mem: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2:
                        mem[parts[0].rstrip(":")] = int(parts[1])
            total = mem.get("MemTotal", 0) / (1024 * 1024)
            avail = mem.get("MemAvailable", mem.get("MemFree", 0)) / (1024 * 1024)
            return round(total, 2), round(avail, 2)

        if system == "Darwin":
            total_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            )
            total = total_bytes / (1024**3)
            return round(total, 2), round(total * 0.5, 2)

        if system == "Windows":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return round(stat.ullTotalPhys / (1024**3), 2), round(stat.ullAvailPhys / (1024**3), 2)
    except Exception:
        pass
    return 8.0, 4.0


def _detect_nvidia_gpu() -> tuple[bool, str | None]:
    """Check for an active NVIDIA GPU via nvidia-smi."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False, None
    try:
        res = subprocess.run(
            validate_subprocess_args(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"]
            ),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        if res.returncode == 0 and res.stdout.strip():
            return True, res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return False, None


def _test_ffmpeg_encoder(ffmpeg_bin: str, encoder: str) -> bool:
    """Verify an FFmpeg H.264 encoder works on this machine via a 1-frame null encode."""
    cmd = validate_subprocess_args(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=128x128:d=0.1",
            "-vframes",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            encoder,
            "-f",
            "null",
            "-",
        ]
    )
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6, check=False, **subprocess_no_window_kwargs())
        return res.returncode == 0
    except Exception:
        return False


def probe_hardware(ffmpeg_bin: str | None = None) -> HardwareProfile:
    """Probe CPU, RAM, GPU, and working FFmpeg encoders to build an execution profile."""
    os_name = platform.system()
    arch = platform.machine().lower()
    cpu_cores = os.cpu_count() or 2
    ram_total_gb, ram_available_gb = _get_memory_gb()
    apple_silicon = os_name == "Darwin" and arch in ("arm64", "aarch64")
    cuda_available, nvidia_name = _detect_nvidia_gpu()

    candidate_encoders: list[str] = []
    if cuda_available:
        candidate_encoders.append("h264_nvenc")
    if apple_silicon or os_name == "Darwin":
        candidate_encoders.append("h264_videotoolbox")
    if os_name in ("Windows", "Linux"):
        candidate_encoders.extend(["h264_qsv", "h264_amf"])
    candidate_encoders.append("libx264")

    working_encoders: list[str] = []
    if ffmpeg_bin:
        for enc in candidate_encoders:
            if _test_ffmpeg_encoder(ffmpeg_bin, enc):
                working_encoders.append(enc)

    if not working_encoders:
        working_encoders = ["libx264"]

    selected_encoder = working_encoders[0]
    low_ram_mode = ram_total_gb <= 9.0

    # Adaptive execution strategy
    if cuda_available and "h264_nvenc" in working_encoders:
        gpu_vendor = "nvidia"
        gpu_name = nvidia_name
        whisper_backend = "faster-whisper"
        whisper_device = "cuda"
        whisper_compute_type = "float16"
        recommended_model = "large-v3-turbo" if ram_total_gb >= 12.0 else "small"
        badge_label = "NVIDIA NVENC"
    elif apple_silicon:
        gpu_vendor = "apple"
        gpu_name = "Apple Silicon GPU"
        whisper_backend = "mlx-whisper"
        whisper_device = "metal"
        whisper_compute_type = "float16"
        recommended_model = "large-v3-turbo" if ram_total_gb >= 16.0 else "small"
        badge_label = "Apple Metal"
    elif "h264_qsv" in working_encoders:
        gpu_vendor = "intel"
        gpu_name = "Intel Quick Sync (iGPU)"
        whisper_backend = "faster-whisper"
        whisper_device = "cpu"
        whisper_compute_type = "int8"
        recommended_model = "tiny"
        badge_label = "Intel QSV"
    elif "h264_amf" in working_encoders:
        gpu_vendor = "amd"
        gpu_name = "AMD AMF GPU"
        whisper_backend = "faster-whisper"
        whisper_device = "cpu"
        whisper_compute_type = "int8"
        recommended_model = "tiny"
        badge_label = "AMD AMF"
    else:
        gpu_vendor = "cpu"
        gpu_name = None
        whisper_backend = "faster-whisper"
        whisper_device = "cpu"
        whisper_compute_type = "int8"
        recommended_model = "tiny"
        badge_label = "CPU Mode"

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name,
        cuda_available=cuda_available,
        apple_silicon=apple_silicon,
        available_encoders=working_encoders,
        selected_encoder=selected_encoder,
        whisper_backend=whisper_backend,
        whisper_device=whisper_device,
        whisper_compute_type=whisper_compute_type,
        recommended_whisper_model=recommended_model,
        low_ram_mode=low_ram_mode,
        sequential_execution=low_ram_mode or gpu_vendor == "cpu",
        badge_label=badge_label,
    )
