#!/usr/bin/env bash
# Reproduce the report's headline results from the included prediction snapshot.
#   ./reproduce.sh            encode text, run the frozen final test, score frozen vs. fine-tuned
#                             MiniLM on the test set, print the summaries
#   ./reproduce.sh --all      also rerun every validation experiment (exps. 1-7)
set -euo pipefail
cd "$(dirname "$0")"
DATA=outputs/datasets/2015_2025_history_v1
EMB=outputs/embeddings/2015_2025_history_v1
RUN="uv run --extra models python -m"

if [ ! -f "$DATA/prediction_dataset.parquet" ]; then
  echo "Missing $DATA. Rebuild it with the full pipeline in README.md." >&2
  exit 1
fi

# 1. Frozen MiniLM segment caches (downloads sentence-transformers/all-MiniLM-L6-v2 once).
for representation in answers qa; do
  if [ ! -f "$EMB/$representation.npz" ]; then
    $RUN models.text_encoder --data "$DATA" --representation "$representation" --output "$EMB"
  fi
done

# 2. Optional: validation experiments (each writes outputs/runs/2015_2025/...; existing runs are skipped).
if [ "${1:-}" = "--all" ]; then
  run() { $RUN models.train "$@" || echo "skipped (existing output or error): $*"; }
  for t in regression classification; do
    run --config models/configs/$t.json                                   # exps. 1-2: linear
    run --config models/configs/mlp_$t.json                               # exps. 1, 3, 4: tuned MLP / attention
    run --config models/configs/mlp_$t.json --statistics-feature-set none # exp. 1: language-only neural
    run --config models/configs/finetune_$t.json                          # exp. 5: frozen vs. fine-tuned
    run --config models/configs/forward_$t.json                           # exp. 6: forward-looking subsets
    for seed in 1 2 3; do                                                 # exp. 7: player shuffle
      run --config models/configs/$t.json --shuffle-scope event_round --shuffle-seed $seed
    done
  done
fi

# 3. Held-out test, frozen configs, run once (a completed run is never repeated).
$RUN models.final_test run
$RUN models.final_test summarize

# 4. Frozen vs. fine-tuned MiniLM on the test set (exp. 5): train the checkpoints if they are
#    missing (about 15-20 min per task on an RTX 3070), then score them on the test split.
for t in regression classification; do
  if [ ! -f "outputs/runs/2015_2025/finetune_${t}_answers_current_history_all/config.json" ]; then
    $RUN models.train --config models/configs/finetune_$t.json
  fi
done
if [ ! -f outputs/final_test/finetune/summary.json ]; then
  $RUN models.finetune_test --output outputs/final_test/finetune
fi
echo "Final test tables: outputs/final_test/summary.md and outputs/final_test/finetune/summary.md"
