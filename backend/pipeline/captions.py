"""Native FFmpeg ASS subtitle & hook banner generator (zero Remotion/Chromium)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from backend.pipeline.transcribe import WordTimestamp


CAPTION_PRESETS = ("karaoke", "one_word_pop", "clean_minimal", "bold_boxed")


@dataclass
class CaptionStyle:
    preset: str = "karaoke"
    font_name: str = "Liberation Sans"
    font_size: int = 72
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#FACC15"
    outline_color: str = "#000000"
    back_color: str = "#000000"
    outline: float = 4.0
    shadow: float = 2.0
    margin_v: int = 340
    words_per_line: int = 4
    uppercase: bool = True


def hex_to_ass_color(hex_color: str, alpha: int = 0) -> str:
    """Convert #RRGGBB + alpha (0=opaque, 255=transparent) to ASS &HAABBGGRR format."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        cleaned = "FFFFFF"
    r, g, b = cleaned[0:2], cleaned[2:4], cleaned[4:6]
    a = f"{max(0, min(255, alpha)):02X}"
    return f"&H{a}{b.upper()}{g.upper()}{r.upper()}"


def format_ass_time(seconds: float) -> str:
    """Format seconds as H:MM:SS.cc for ASS dialogue lines."""
    s = max(0.0, float(seconds))
    hours = int(s // 3600)
    minutes = int((s % 3600) // 60)
    secs = int(s % 60)
    centis = int(round((s - int(s)) * 100))
    if centis >= 100:
        centis = 0
        secs += 1
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def escape_ass_text(text: str) -> str:
    """Escape ASS control characters so user/transcript text never corrupts tags."""
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def _chunk_words(words: list[WordTimestamp], chunk_size: int) -> list[list[WordTimestamp]]:
    chunks: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    for w in words:
        current.append(w)
        if len(current) >= chunk_size or w.word.endswith((".", "!", "?")):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def generate_ass_subtitles(
    words: Iterable[WordTimestamp],
    style: CaptionStyle | None = None,
    clip_start_offset: float = 0.0,
    hook_text: str | None = None,
    hook_duration_sec: float = 4.0,
) -> str:
    """Generate a complete 1080x1920 ASS subtitle script with optional top hook banner."""
    st = style or CaptionStyle()
    if st.preset not in CAPTION_PRESETS:
        raise ValueError(f"Unsupported caption preset '{st.preset}'. Expected one of {CAPTION_PRESETS}.")

    primary_ass = hex_to_ass_color(st.primary_color, alpha=0)
    highlight_ass = hex_to_ass_color(st.highlight_color, alpha=0)
    outline_ass = hex_to_ass_color(st.outline_color, alpha=0)
    back_alpha = 60 if st.preset == "bold_boxed" else 140
    back_ass = hex_to_ass_color(st.back_color, alpha=back_alpha)
    border_style = 3 if st.preset == "bold_boxed" else 1
    bold_flag = -1 if st.preset in ("karaoke", "one_word_pop", "bold_boxed") else 0

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            "PlayResX: 1080",
            "PlayResY: 1920",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 2",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Default,{st.font_name},{st.font_size},{primary_ass},{highlight_ass},{outline_ass},{back_ass},"
            f"{bold_flag},0,0,0,100,100,0,0,{border_style},{st.outline},{st.shadow},2,64,64,{st.margin_v},1",
            f"Style: HookBanner,{st.font_name},62,{hex_to_ass_color('#FFFFFF')},{highlight_ass},"
            f"{hex_to_ass_color('#111827')},{hex_to_ass_color('#4F46E5', 25)},-1,0,0,0,100,100,0,0,3,12,0,8,72,72,180,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []

    # Optional top hook banner / keyword title for first 3-5 seconds
    if hook_text and hook_text.strip():
        clean_hook = escape_ass_text(hook_text.strip().upper())
        dur = max(1.0, min(8.0, float(hook_duration_sec)))
        events.append(
            f"Dialogue: 2,{format_ass_time(0.0)},{format_ass_time(dur)},HookBanner,,0,0,0,,{{\\fad(180,250)}}{clean_hook}"
        )

    word_list = [
        WordTimestamp(
            word=w.word.upper() if st.uppercase else w.word,
            start=max(0.0, w.start - clip_start_offset),
            end=max(0.05, w.end - clip_start_offset),
            confidence=w.confidence,
        )
        for w in words
        if (w.end - clip_start_offset) > 0.0
    ]

    if st.preset == "one_word_pop":
        for w in word_list:
            txt = escape_ass_text(w.word)
            pop = r"{\fscx90\fscy90\t(0,90,\fscx112\fscy112)\t(90,180,\fscx100\fscy100)\c" + highlight_ass + "}"
            events.append(
                f"Dialogue: 1,{format_ass_time(w.start)},{format_ass_time(w.end)},Default,,0,0,0,,{pop}{txt}"
            )
    else:
        chunks = _chunk_words(word_list, max(1, st.words_per_line))
        for chunk in chunks:
            c_start = chunk[0].start
            c_end = max(c_start + 0.1, chunk[-1].end)

            if st.preset == "karaoke":
                # Emit active-word highlighted line per word step for crisp color pop
                for active_idx, active_word in enumerate(chunk):
                    w_start = active_word.start
                    w_end = max(w_start + 0.06, active_word.end)
                    parts: list[str] = []
                    for i, token in enumerate(chunk):
                        escaped = escape_ass_text(token.word)
                        if i == active_idx:
                            parts.append(f"{{\\c{highlight_ass}\\fscx108\\fscy108}}{escaped}{{\\c{primary_ass}\\fscx100\\fscy100}}")
                        else:
                            parts.append(escaped)
                    events.append(
                        f"Dialogue: 1,{format_ass_time(w_start)},{format_ass_time(w_end)},Default,,0,0,0,,{' '.join(parts)}"
                    )
            else:
                line_text = " ".join(escape_ass_text(w.word) for w in chunk)
                events.append(
                    f"Dialogue: 1,{format_ass_time(c_start)},{format_ass_time(c_end)},Default,,0,0,0,,{line_text}"
                )

    return header + "\n" + "\n".join(events) + "\n"


def write_ass_file(
    output_path: str | Path,
    words: Iterable[WordTimestamp],
    style: CaptionStyle | None = None,
    clip_start_offset: float = 0.0,
    hook_text: str | None = None,
    hook_duration_sec: float = 4.0,
) -> Path:
    """Write generated ASS subtitles to disk and return the resolved Path."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    content = generate_ass_subtitles(
        words=words,
        style=style,
        clip_start_offset=clip_start_offset,
        hook_text=hook_text,
        hook_duration_sec=hook_duration_sec,
    )
    out.write_text(content, encoding="utf-8")
    return out
