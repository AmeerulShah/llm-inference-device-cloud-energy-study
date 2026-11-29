# Source this before any run. Keeps every tool, cache and model inside this project folder (lab/ is git-ignored).
export PROJ="${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export LAB="$PROJ/lab"
export PATH="$LAB/bin:$LAB/bin/llama/llama-b12801:$LAB/venv/bin:$PATH"
export HF_HOME="$LAB/hf-home" HF_HUB_DISABLE_TELEMETRY=1
export UV_CACHE_DIR="$LAB/uv-cache" UV_PYTHON_INSTALL_DIR="$LAB/python" UV_TOOL_DIR="$LAB/uv-tools"
export XDG_CACHE_HOME="$LAB/cache" MPLCONFIGDIR="$LAB/cache/mpl" PIP_CACHE_DIR="$LAB/cache/pip" TMPDIR="$LAB/tmp"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
