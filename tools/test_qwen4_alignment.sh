#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh tools/build_qwen4.sh
trace=$(mktemp -d build/alignment.XXXXXX)
echo "Alignment traces: $trace"
unset QWEN_TRACE_LAYER
run_short() {
  label=$1
  shift
  if ! build/qwen4-runner --golden tests/golden/qwen4-mlx-short --trace "$trace/$label" "$@" 2>"$trace/$label.log"; then
    cat "$trace/$label.log" >&2
    return 1
  fi
  cat "$trace/$label.log"
  .venv-golden/bin/python tools/compare_qwen4.py --exact "$trace/$label"
}
run_short short
grep -Eq 'expert_hits=[1-9][0-9]* ' "$trace/short.log"
run_short eviction --expert-cache-mb 609
build/qwen4-runner --qsa-fixture tests/golden/qwen4-mlx-qsa --trace "$trace/qsa"
.venv-golden/bin/python tools/qsa_alignment.py --trace "$trace/qsa"
