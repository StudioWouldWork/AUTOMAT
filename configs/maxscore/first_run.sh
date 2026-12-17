#!/usr/bin/env bash
# First max-score run: gpt-oss-20b on GSM8K-Platinum, on the local GPU, in three arms. Costs $0.
# Needs: Ollama and uv. lm-eval runs in its own environment through uvx, so it never touches uv.lock.
# Start Ollama with parallel slots first:  OLLAMA_NUM_PARALLEL=4 ollama serve
# Usage, from the repo root: bash configs/maxscore/first_run.sh [limit]   (default 200; "all" = 1,209)
set -euo pipefail
LIMIT="${1:-200}"
MODEL="${MODEL:-gpt-oss:20b}"
LM_EVAL=(uvx --from "lm-eval[api]==0.4.13" lm_eval)
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="runs/maxscore/$(date +%Y%m%d-%H%M%S)-${MODEL//[:\/]/-}"
mkdir -p "$OUT"
LIMIT_ARG=()
[ "$LIMIT" != "all" ] && LIMIT_ARG=(--limit "$LIMIT")

ollama pull "$MODEL"
git rev-parse HEAD > "$OUT/commit.txt"
echo "$MODEL" > "$OUT/model.txt"
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > "$OUT/gpu.csv"

# GPU power every 0.5 s, for joules (docs/benchmarks.md, bits per joule)
nvidia-smi --query-gpu=timestamp,power.draw --format=csv,noheader,nounits -lms 500 > "$OUT/power.csv" &
PWR=$!
trap 'kill $PWR 2>/dev/null || true' EXIT

ARGS=(--model local-chat-completions
      --model_args "model=$MODEL,base_url=http://localhost:11434/v1/chat/completions,num_concurrent=4,max_retries=3,tokenized_requests=False"
      --apply_chat_template
      --gen_kwargs max_gen_toks=4096
      --include_path "$HERE/tasks"
      --log_samples "${LIMIT_ARG[@]}")

# 1. The fixed harness, untouched: lm-eval's own task, greedy, one answer per question.
date +%s > "$OUT/t0_greedy"
"${LM_EVAL[@]}" "${ARGS[@]}" --tasks gsm8k_platinum_cot_zeroshot --output_path "$OUT/greedy"
# 2. Same prompt and scorer; 8 samples and a majority vote around the model.
date +%s > "$OUT/t0_maj8"
"${LM_EVAL[@]}" "${ARGS[@]}" --tasks gsm8k_platinum_cot_zeroshot_maj8 --output_path "$OUT/maj8"
# 3. The full gate: trust learned on GSM8K train, frozen, then program checks and early stopping.
date +%s > "$OUT/t0_gate"
uv run --with datasets python scripts/maxscore_gate.py --out "$OUT" --model "$MODEL" \
  --limit "$([ "$LIMIT" = all ] && echo 0 || echo "$LIMIT")"
date +%s > "$OUT/t_end"
# Optional, separate arm: the gate with self-memory, in two question orders.
#   uv run --with datasets python scripts/maxscore_gate.py --out "$OUT" --self-memory --order-seed 1

uv run python scripts/maxscore_gap.py "$OUT" --ceiling 1.0 | tee "$OUT/gap.md"
