# shellcheck shell=bash disable=SC2034
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Shared settings for start.sh, stop.sh and scripts/*.sh (1x CMP 170HX, 64 GB, sm_80).
# A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PREPARE=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never executed)
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Model checkpoint (mounted read-only at /models/qwen4).
# ~20.5 GB of the 44.19 GB file is the 8-bit n-gram PLE table (streams from host RAM; 21.35 GiB text GPU weights).
MODEL_REPO="${MODEL_REPO:-Morrowmake/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake}"
HF_REVISION="${HF_REVISION:-main}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Qwen4-35B-A3B-FITQ-5.00bpw}"
MODEL_LABEL="${MODEL_LABEL:-Qwen4-35B-A3B (FITQ 5.00 bpw)}"
MODEL_FILE="${MODEL_FILE:-Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq}"
MODEL_SHA256="${MODEL_SHA256:-fc8ddd6808800056c2cd20972a1253ea29c7287c78c94eba82b9da070a53a047}"
MODEL_MOUNT=/models/qwen4
MODEL_FETCH="${MODEL_FETCH:-1}"
QUANT_LABEL="FITQ 5.00 bpw (44.19 GB disk / 21.35 GiB GPU)"
CKPT_GIB=45

# Standalone DFlash2 drafter (mounted read-only at /models/draft).
DRAFTS="${DRAFTS:-1}"
DRAFTER_REPO="${DRAFTER_REPO:-Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake}"
DRAFTER_REV="${DRAFTER_REV:-main}"
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw}"
DRAFTER_FILE="${DRAFTER_FILE:-Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake.fitq}"
DRAFTER_SHA256="${DRAFTER_SHA256:-074424d6f9fcefbb37cdaa0cf7af6b54b9cbb2db77738b01c6a3dad7a432ef0d}"
DRAFTER_MOUNT=/models/draft
DRAFTER_FETCH="${DRAFTER_FETCH:-1}"
drafts_label() { if [[ "$DRAFTS" == 1 ]]; then echo DFlash2; else echo off; fi; }

# GPU selection and CUDA architecture (CMP 170HX / A100: GA100, sm_80, 64 GB HBM2e).
GPU_ID="${GPU_ID:-0}"
SM="${SM:-80}"
GPU_LABEL="${GPU_LABEL:-CMP 170HX}"
ZIG_CPU="${ZIG_CPU:-x86_64_v3}"

# Pinned upstream TensorFold 1.3.10 + patches/*.patch.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-2866350d5c4230832e5f2807f9e78d6172056275}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
HOST_ARCH="$(uname -m)"
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG=v0.2.8
XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa
TF_ASSETS_URL="${TF_ASSETS_URL:-https://github.com/ashhart/TensorFold/releases/download/v1.3.10/tensorfold-1.3.10-macos-arm64.tar.gz}"
TF_ASSETS_SHA256="${TF_ASSETS_SHA256:-0ec7f60b3ba2f8159c1f70e7413b37f0ef968f7031a3d62f35c8e074fb3f9a73}"
case "$HOST_ARCH" in
  x86_64|amd64)
    ZIG_ARCH="x86_64"
    ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
    ;;
  aarch64|arm64)
    ZIG_ARCH="aarch64"
    ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
    ;;
  *) echo "unsupported host architecture: $HOST_ARCH" >&2; exit 1 ;;
esac
if [[ "$SM" == 70 ]]; then
  CUDA_VERSION="${CUDA_VERSION:-12.8.1}"
else
  CUDA_VERSION="${CUDA_VERSION:-13.3.1}"
fi
UBUNTU="${UBUNTU:-ubuntu24.04}"
BUILD_BASE_IMAGE="${BUILD_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU}}"
RUNTIME_BASE_IMAGE="${RUNTIME_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}}"
IMAGE="${IMAGE:-tensorfold-fitq:${TF_REF:0:7}-sm${SM}}"
_sha256_stream() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi
}
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch 2>/dev/null || true
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF sm-$SM cpu-$ZIG_CPU zig-$ZIG_VERSION-$ZIG_ARCH-$ZIG_SHA256 $BUILD_BASE_IMAGE $RUNTIME_BASE_IMAGE xgrammar-$XGRAMMAR_TAG-$XGRAMMAR_REF assets-$TF_ASSETS_SHA256"
  ) | _sha256_stream | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-170hx-tf}"

# Serving defaults: hardware-adaptive by GPU VRAM tier (AUTO_SCALE=1) when CONTEXT/PARALLEL are unset or "auto".
#   40 GiB:  4 x 128K (0.52M int8 KV)    |  80 GiB: 12 x 256K (3.15M int8 KV, +8 GiB prompt cache)
#   48 GiB:  4 x 256K (1.05M int8 KV)    |  96 GiB: 16 x 256K (4.19M int8 KV, +8+ GiB prompt cache)
#   64 GiB:  8 x 256K (2.10M int8 KV, +8 GiB prompt cache)  [default / fallback when nvidia-smi unavailable]
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
AUTO_SCALE="${AUTO_SCALE:-1}"
KV_DTYPE="${KV_DTYPE:-int8}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
VISION="${VISION:-1}"
VISION_URLS="${VISION_URLS:-0}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-}"

GPU_VRAM_MIB="${GPU_VRAM_MIB:-}"
if [[ -z "$GPU_VRAM_MIB" && "$GPU_ID" =~ ^[0-9]+$ ]]; then
  GPU_VRAM_MIB=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9' || true)
fi

_auto_ctx=262144
_auto_par=8
VRAM_TIER_LABEL="64 GiB default"
if [[ "$AUTO_SCALE" == 1 && "$GPU_VRAM_MIB" =~ ^[0-9]+$ ]] && (( 10#$GPU_VRAM_MIB > 0 )); then
  if (( 10#$GPU_VRAM_MIB < 36000 )); then
    _auto_ctx=131072; _auto_par=2; VRAM_TIER_LABEL="32 GiB tier"
  elif (( 10#$GPU_VRAM_MIB < 45000 )); then
    _auto_ctx=131072; _auto_par=4; VRAM_TIER_LABEL="40 GiB tier"
  elif (( 10#$GPU_VRAM_MIB < 58000 )); then
    _auto_ctx=262144; _auto_par=4; VRAM_TIER_LABEL="48 GiB tier"
  elif (( 10#$GPU_VRAM_MIB < 74000 )); then
    _auto_ctx=262144; _auto_par=8; VRAM_TIER_LABEL="64 GiB tier"
  elif (( 10#$GPU_VRAM_MIB < 90000 )); then
    _auto_ctx=262144; _auto_par=12; VRAM_TIER_LABEL="80 GiB tier"
  else
    _auto_ctx=262144; _auto_par=16; VRAM_TIER_LABEL="96 GiB+ tier"
  fi
  if [[ "$KV_DTYPE" == bf16 ]]; then
    _auto_par=$(( _auto_par / 2 ))
    (( _auto_par < 1 )) && _auto_par=1
  fi
fi

if [[ -z "${CONTEXT:-}" || "${CONTEXT:-}" == auto ]]; then CONTEXT="$_auto_ctx"; fi
if [[ -z "${PARALLEL:-}" || "${PARALLEL:-}" == auto ]]; then PARALLEL="$_auto_par"; fi
unset _auto_ctx _auto_par

export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-1}"

# 21.35 GiB text GPU weights + 0.49 GiB DFlash2 (8.00 bpw plain8) + ~2.1 GiB CUDA/runtime scratch (~24 GiB),
# plus +1.52 GiB (+1,552 MiB measured) for the Qwen4 ViT vision tower + scratch when VISION=1 (~26 GiB).
# Qwen4-35B-A3B KV cache (10 full-attention layers, 2 KV heads, head_dim 256 + indexer + pooled):
#   bf16 = 23,680 B/tok, int8 = 13,600 B/tok, plus ~64 MiB fixed GDN/conv/PLE state per stream.
WEIGHTS_GIB="${WEIGHTS_GIB:-$(( VISION == 1 ? 26 : 24 ))}"
kv_mib() {
  local ctx=${1:-$CONTEXT} per=23680
  [[ "$KV_DTYPE" == int8 ]] && per=13600
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  echo $(( (per * ctx + 1048575) / 1048576 + 64 ))
}
mem_need_gib() {
  local ctx=${1:-$CONTEXT} par=${2:-$PARALLEL}
  [[ "$par" =~ ^[0-9]+$ ]] || par=$PARALLEL
  echo $(( (WEIGHTS_GIB * 1024 + par * $(kv_mib "$ctx")) / 1024 + MEM_SLACK_GIB + MEM_FLOOR_GIB ))
}
MEM_SLACK_GIB="${MEM_SLACK_GIB:-2}"
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
# Host RAM floor: Qwen4-35B-A3B keeps the ~20.5 GB 8-bit n-gram PLE table in host RAM.
HOST_MEM_FLOOR_GIB="${HOST_MEM_FLOOR_GIB:-28}"
HOST_MEM_OOM_GIB="${HOST_MEM_OOM_GIB:-6}"

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-fitq}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/qwen4-35b-a3b-170hx-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-fitq/logs/qwen4-35b-a3b-170hx}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-15}"
PREPARED_MARKER="$STATE_DIR/prepared"
VERIFIED_MARKER="$STATE_DIR/verified"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# Size and mtime of the weight files: a change makes prepare.sh re-verify SHA-256.
weights_stamp() {
  local f out=""
  local -a files=("$MODEL_DIR/$MODEL_FILE")
  [[ "$DRAFTS" == 1 ]] && files+=("$DRAFTER_DIR/$DRAFTER_FILE")
  for f in "${files[@]}"; do
    out+="$(stat -c '%s %Y' "$f" 2>/dev/null || echo missing) "
  done
  echo "$out"
}
prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_DIR drafts=$DRAFTS $(weights_stamp)image=$label patches=$(image_hash)"
}
