#!/usr/bin/env bash
# Runs the generation scorecard (every model setup at once) and then the speed table (alone).
#
#   cd /workspace/Thai-QGen && nohup bash evaluation/cloud/run_eval.sh > runs/eval.log 2>&1 &
#
# The scorecard's five setups run as five processes against the one Ollama server, so its quality
# numbers come fast; their seconds are contended and not for speed comparisons. The speed table
# then runs with nothing else on the GPU. Progress: runs/eval-logs/*.log; results: runs/scorecard/,
# runs/speed/, evaluation/reports/scorecard.md and evaluation/reports/speed_table.md. Writes
# runs/eval-logs/DONE at the end. The verifier is the scripts' default (typhoon); pass
# VERIFIER=gemma (after eval_setup.sh --with-gemma) to reproduce the v2 reports.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OLLAMA_HOST=127.0.0.1:11434 PYTHONIOENCODING=utf-8
SETUPS=("app=typhoon:full" "base=typhoon-base-ce0a:full" "base-short=typhoon-base-ce0a:short"
        "sft=qgen-typhoon-sft:short" "qwen=qwen:full")
N_ITEMS="${N_ITEMS:-6}"
VERIFIER="${VERIFIER:-typhoon}"
mkdir -p runs/eval-logs
rm -f runs/eval-logs/DONE

echo "$(date -u +%FT%TZ) scorecard: ${#SETUPS[@]} setups in parallel, $N_ITEMS items per lesson"
pids=()
for setup in "${SETUPS[@]}"; do
    name="${setup%%=*}"
    uv run python evaluation/scorecard.py --config "$setup" -n "$N_ITEMS" --verifier "$VERIFIER" \
        --report "runs/eval-logs/report-$name.md" > "runs/eval-logs/scorecard-$name.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$(date -u +%FT%TZ) scorecard processes finished (status $status)"
configs=()
for setup in "${SETUPS[@]}"; do configs+=(--config "$setup"); done
uv run python evaluation/scorecard.py --report-only "${configs[@]}" -n "$N_ITEMS" --verifier "$VERIFIER" \
    > runs/eval-logs/scorecard-report.log 2>&1

echo "$(date -u +%FT%TZ) speed table"
uv run python evaluation/speed_table.py > runs/eval-logs/speed.log 2>&1 || status=1
echo "$(date -u +%FT%TZ) done (status $status)"
echo "$status" > runs/eval-logs/DONE
