#!/bin/sh
# Final evaluation on the held-out test split: about 20 minutes and $35 of API usage.
# Writes to results/<prefix>_*, so the committed runs are left untouched for comparison.
#   ./run_test_evals.sh            -> results/rerun_test_opus, ...
#   ./run_test_evals.sh myprefix   -> results/myprefix_test_opus, ...
set -e
PREFIX="${1:-rerun}"
uv run rag eval-retrieval --split test
uv run rag eval-answers --split test --name "${PREFIX}_test_opus"
uv run rag eval-answers --split test --limit 60 --model claude-haiku-5-5 --name "${PREFIX}_test_haiku_first60"
uv run rag eval-abstention --name "${PREFIX}_abstention_out_of_scope"
uv run rag eval-answers --split test --limit 20 --mask-relevant --name "${PREFIX}_test_masked_first20"
