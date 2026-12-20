#!/usr/bin/env bash
# Build `export_onnx/mobilenet_evk1000.xmodel` + bit-exact INT8 `export_onnx/reference/`
# for Liscotech EVK1000 (Zynq UltraScale+ XCZU4EV, DPUCZDX8G_ISA1_B4096, fingerprint 0x101000056010407)
# using the official CPU-only Vitis AI 3.0 container (Slide 3 & Slide 28 — no GPU needed).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${VITIS_IMAGE:-xilinx/vitis-ai-pytorch-cpu:latest}"

EXTRA_ARGS=()
if command -v docker >/dev/null 2>&1; then
    RUNTIME="docker"
    # Sur Fedora, 'docker' est souvent un wrapper vers podman
    if docker --version 2>/dev/null | grep -qi podman; then
        EXTRA_ARGS+=(--userns=keep-id)
    fi
elif command -v podman >/dev/null 2>&1; then
    RUNTIME="podman"
    EXTRA_ARGS+=(--userns=keep-id)
else
    echo "[ERROR] Neither docker nor podman found in PATH. Run this script in a standard host terminal with Docker installed."
    exit 1
fi

echo "[Vitis AI 3.0] Quantizing & compiling MobileNetDPU -> export_onnx/mobilenet_evk1000.xmodel ..."
"$RUNTIME" run --rm -it \
    "${EXTRA_ARGS[@]}" \
    -v "$REPO_ROOT":/workspace:Z \
    -w /workspace \
    "$IMAGE" \
    bash -lc "source /etc/profile.d/conda.sh 2>/dev/null || true; conda activate vitis-ai-pytorch && python scripts/compile_evk1000_xmodel.py \"\$@\"" -- "$@"