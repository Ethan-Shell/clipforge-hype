#!/usr/bin/env bash
set -euo pipefail

# ClipForge single-installer build script for macOS and Linux.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OS="$(uname -s)"
ARCH="$(uname -m)"

if [[ -z "${TARGET_TRIPLE:-}" ]]; then
  if [[ "$OS" == "Darwin" ]]; then
    if [[ "$ARCH" == "arm64" ]]; then
      TARGET_TRIPLE="aarch64-apple-darwin"
    else
      TARGET_TRIPLE="x86_64-apple-darwin"
    fi
  else
    if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
      TARGET_TRIPLE="aarch64-unknown-linux-gnu"
    else
      TARGET_TRIPLE="x86_64-unknown-linux-gnu"
    fi
  fi
fi

BIN_DIR="$ROOT_DIR/src-tauri/binaries"
mkdir -p "$BIN_DIR"

echo "==> [1/4] Building React + TypeScript frontend..."
npm install
npm run build

echo "==> [2/4] Packaging Python FastAPI sidecar (--onedir) for $TARGET_TRIPLE..."
python3 -m venv "$ROOT_DIR/.build-venv"
"$ROOT_DIR/.build-venv/bin/python" -m pip install --upgrade pip pyinstaller
"$ROOT_DIR/.build-venv/bin/python" -m pip install -r backend/requirements.txt
"$ROOT_DIR/.build-venv/bin/pyinstaller" --clean --noconfirm backend/clipforge-backend.spec

SIDECAR_DIST="$ROOT_DIR/dist/clipforge-backend"
rm -rf "$BIN_DIR/clipforge-backend-runtime"
cp -R "$SIDECAR_DIST" "$BIN_DIR/clipforge-backend-runtime"

cat > "$BIN_DIR/clipforge-backend-$TARGET_TRIPLE" <<'EOF'
#!/usr/bin/env bash
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$DIR/clipforge-backend-runtime/clipforge-backend" "$@"
EOF
chmod +x "$BIN_DIR/clipforge-backend-$TARGET_TRIPLE"

echo "==> [3/4] Staging static ffmpeg, ffprobe, and yt-dlp for $TARGET_TRIPLE..."
if [[ ! -f "$BIN_DIR/yt-dlp-$TARGET_TRIPLE" ]]; then
  if [[ "$OS" == "Darwin" ]]; then
    YTDLP_URL="https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_macos"
  else
    YTDLP_URL="https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux"
  fi
  curl -fsSL "$YTDLP_URL" -o "$BIN_DIR/yt-dlp-$TARGET_TRIPLE"
  chmod +x "$BIN_DIR/yt-dlp-$TARGET_TRIPLE"
fi

if [[ ! -f "$BIN_DIR/ffmpeg-$TARGET_TRIPLE" || ! -f "$BIN_DIR/ffprobe-$TARGET_TRIPLE" ]]; then
  if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
    cp "$(command -v ffmpeg)" "$BIN_DIR/ffmpeg-$TARGET_TRIPLE"
    cp "$(command -v ffprobe)" "$BIN_DIR/ffprobe-$TARGET_TRIPLE"
    chmod +x "$BIN_DIR/ffmpeg-$TARGET_TRIPLE" "$BIN_DIR/ffprobe-$TARGET_TRIPLE"
  else
    echo "ERROR: Place static ffmpeg and ffprobe in PATH or $BIN_DIR before running build_desktop.sh" >&2
    exit 1
  fi
fi

echo "==> [4/4] Building Tauri 2 single installer..."
npx tauri build

echo "==> Done! Installers are in src-tauri/target/release/bundle/"
