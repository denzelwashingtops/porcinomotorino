#!/bin/bash
# Porcino Motorino: Qwen3.8 Flash-Next IQ3_S on 4x MI50 (256K ctx, MTP + vision)
#
# Quick start:
#   ./serve-qfn.sh
#
# Common overrides:
#   MODEL_DIR=/path/to/QFNAb CTX=65536 PORT=8081 ./serve-qfn.sh
#   DRAFT=none ./serve-qfn.sh                   # disable MTP speculative decoding
#   MMPROJ=none ./serve-qfn.sh                  # disable vision projector
#   AR_INT8=0 ./serve-qfn.sh                    # BF16 prefill AllReduce wire (exact vs INT8)
#   UBATCH=512 ./serve-qfn.sh                   # faster long-prompt prefill (>= 2K tok, +2 GB VRAM/GPU)
#   REASONING_EFFORT=none ./serve-qfn.sh        # omit xhigh reasoning override
#   DRY_RUN=1 ./serve-qfn.sh                    # print command without launching
#   ./serve-qfn.sh --slot-save-path ./cache     # forward extra args to llama-server

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

LLAMA_SERVER="${LLAMA_SERVER:-./build/bin/llama-server}"
MODEL_DIR="${MODEL_DIR:-models/QFNAb}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-262144}"
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-320}"
GPUS="${GPUS:-0,1,2,3}"
AR_INT8="${AR_INT8:-2}"
REASONING_EFFORT="${REASONING_EFFORT:-xhigh}"

first_match() {
  local f
  for f in "$@"; do
    if [ -f "$f" ]; then
      printf '%s\n' "$f"
      return 0
    fi
  done
  return 1
}

if [ -z "${MODEL:-}" ]; then
  MODEL="$(first_match "$MODEL_DIR"/IQ3_S/*.gguf || true)"
  if [ -z "$MODEL" ]; then
    for f in "$MODEL_DIR"/*.gguf; do
      [ -f "$f" ] || continue
      case "$(basename "$f")" in
        mtp-*|mmproj-*) continue ;;
      esac
      MODEL="$f"
      break
    done
  fi
fi
if [ -z "${DRAFT:-}" ]; then
  DRAFT="$(first_match "$MODEL_DIR"/MTP/*.gguf "$MODEL_DIR"/mtp-*Q8_0*.gguf "$MODEL_DIR"/mtp-*.gguf || true)"
fi
if [ -z "${MMPROJ:-}" ]; then
  MMPROJ="$(first_match "$MODEL_DIR"/VISION/*.gguf "$MODEL_DIR"/mmproj-*.gguf || true)"
fi

[ -x "$LLAMA_SERVER" ] || { echo "Missing server binary: $LLAMA_SERVER (build first)"; exit 1; }
[ -n "$MODEL" ] && [ -f "$MODEL" ] || { echo "Missing model GGUF under $MODEL_DIR/IQ3_S/ (or set MODEL=...)"; exit 1; }

# 23,25 (24/24+out) balances the MTP server (Pair 1 also handles t_h_nextn D2H + blk.48).
# Without a drafter, 21,27 (22/26+out) is faster for prefill.
if [ -n "${DRAFT:-}" ] && [ "$DRAFT" != "none" ]; then
  [ -f "$DRAFT" ] || { echo "Missing draft GGUF: $DRAFT (set DRAFT=none to disable)"; exit 1; }
  DEFAULT_SPLIT="23,25"
else
  DRAFT=""
  DEFAULT_SPLIT="21,27"
fi

if [ -n "${MMPROJ:-}" ] && [ "$MMPROJ" != "none" ]; then
  [ -f "$MMPROJ" ] || { echo "Missing mmproj GGUF: $MMPROJ (set MMPROJ=none to disable)"; exit 1; }
else
  MMPROJ=""
fi

LAYER_SPLIT="${LLAMA_TP_LAYER_SPLIT:-$DEFAULT_SPLIT}"
EFF_AR_INT8="${GGML_CUDA_AR_P2P_INT8:-$AR_INT8}"

echo "model:  $MODEL"
echo "draft:  ${DRAFT:-disabled}"
echo "mmproj: ${MMPROJ:-disabled}"
echo "split:  $LAYER_SPLIT  ctx: $CTX  ubatch: $UBATCH  ar_int8: $EFF_AR_INT8"

ARGS=(
  -m "$MODEL"
  -ngl 999 -fa on -sm tensor
  -b "$BATCH" -ub "$UBATCH" -c "$CTX"
  --jinja -np 1
  --host "$HOST" --port "$PORT"
)

if [ -n "$DRAFT" ]; then
  ARGS+=(-md "$DRAFT" --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-ngl 999)
fi
if [ -n "$MMPROJ" ]; then
  ARGS+=(--mmproj "$MMPROJ" --image-max-tokens 2048)
fi
if [ "$REASONING_EFFORT" != "none" ]; then
  ARGS+=(--chat-template-kwargs "{\"reasoning_effort\":\"$REASONING_EFFORT\"}" --reasoning-budget -1)
fi
ARGS+=("$@")

ENV_VARS=(
  "HIP_VISIBLE_DEVICES=$GPUS"
  "LLAMA_TP_GROUP=${LLAMA_TP_GROUP:-2}"
  "LLAMA_TP_LAYER_SPLIT=$LAYER_SPLIT"
  "GGML_CUDA_VIRTUAL_PER_GPU=${GGML_CUDA_VIRTUAL_PER_GPU:-1}"
  "GGML_CUDA_HC_PERSIST=${GGML_CUDA_HC_PERSIST:-4}"
  "GGML_CUDA_HCP_AR=${GGML_CUDA_HCP_AR:-1}"
  "GGML_CUDA_HCP_INJ=${GGML_CUDA_HCP_INJ:-1}"
  "GGML_CUDA_DISABLE_GRAPHS=${GGML_CUDA_DISABLE_GRAPHS:-1}"
  "LLAMA_MTP_DRAFT_VOCAB=${LLAMA_MTP_DRAFT_VOCAB:-98304}"
  "LLAMA_CKPT_LAST_VERIFY=${LLAMA_CKPT_LAST_VERIFY:-1}"
  "LLAMA_HC_Q8=${LLAMA_HC_Q8:-1}"
  "LLAMA_BF16_F32=${LLAMA_BF16_F32:-1}"
  "LLAMA_SHEXP_Q8=${LLAMA_SHEXP_Q8:-1}"
  "GGML_CUDA_HCP_MOE_IQ=${GGML_CUDA_HCP_MOE_IQ:-1}"
  "GGML_CUDA_AR_P2P_PULL=${GGML_CUDA_AR_P2P_PULL:-1}"
  "GGML_CUDA_HCP_EARLY_Q=${GGML_CUDA_HCP_EARLY_Q:-1}"
  "GGML_CUDA_HCP_OUT_FUSE=${GGML_CUDA_HCP_OUT_FUSE:-1}"
  "GGML_GDN_CONV_FAST=${GGML_GDN_CONV_FAST:-1}"
  "LLAMA_FAST_SAMPLE=${LLAMA_FAST_SAMPLE:-1}"
  "GGML_CUDA_GCN_Q6K_MV=${GGML_CUDA_GCN_Q6K_MV:-1}"
  "LLAMA_QWEN4_HEAD_FUSE=${LLAMA_QWEN4_HEAD_FUSE:-1}"
  "LLAMA_HC_HEAD_Q8=${LLAMA_HC_HEAD_Q8:-2}"
  "GGML_CUDA_GCN_BF16_MV=${GGML_CUDA_GCN_BF16_MV:-1}"
  "GGML_GDN_DEC_NT=${GGML_GDN_DEC_NT:-1}"
  "GGML_CUDA_HCP_AR_BF16=${GGML_CUDA_HCP_AR_BF16:-1}"
  "GGML_META_GRAPH_OPT=${GGML_META_GRAPH_OPT:-1}"
  "GGML_CUDA_TOPK_MOE_PREFILL=${GGML_CUDA_TOPK_MOE_PREFILL:-1}"
  "GGML_CUDA_SHEXP_GATE_FUSE=${GGML_CUDA_SHEXP_GATE_FUSE:-2}"
  "GGML_CUDA_AR_P2P_INT8=${GGML_CUDA_AR_P2P_INT8:-$AR_INT8}"
  "GGML_CUDA_GCN_KQ_MOE_IQ2S_BN16=${GGML_CUDA_GCN_KQ_MOE_IQ2S_BN16:-1}"
  "GGML_CUDA_GCN_KQ_MOE_FUSE_GU=${GGML_CUDA_GCN_KQ_MOE_FUSE_GU:-1}"
  "GGML_CUDA_GCN_Q8_V4=${GGML_CUDA_GCN_Q8_V4:-1}"
  "GGML_CUDA_GCN_Q8_64=${GGML_CUDA_GCN_Q8_64:-1}"
  "GGML_CUDA_GCN_MOE_OUT16=${GGML_CUDA_GCN_MOE_OUT16:-1}"
  "LLAMA_SPEC_REJ_SAMPLE=${LLAMA_SPEC_REJ_SAMPLE:-1}"
)

if [ "${DRY_RUN:-0}" != "0" ]; then
  printf 'env \\\n'
  printf '  %q \\\n' "${ENV_VARS[@]}"
  printf '  %q' "$LLAMA_SERVER"
  printf ' %q' "${ARGS[@]}"
  printf '\n'
  exit 0
fi

exec env "${ENV_VARS[@]}" "$LLAMA_SERVER" "${ARGS[@]}"
