#!/bin/sh
# Run from the project root after building. Optionally pass pack/runner/metallib.
set -eu
mtp=${1:-packed/qwen4-mtp-q8-affine}
runner=${2:-build/qwen4-runner}
kernels=${3:-build/qwen4.metallib}
out=$(mktemp -d build/mtp-test.XXXXXX)
echo "MTP test logs: $out"
check_prompt() {
  name=$1
  prompt=$2
  shift 2
  for mode in plain mtp; do
    log="$out/$name.$mode.log"
    if [ "$mode" = mtp ]; then
      "$runner" --kernels "$kernels" --pack packed/qwen4-35b-a3b-mlx-4bit --prompt "$prompt" --mtp "$mtp" \
        --profile-decode --dump-generated-ids "$@" >"$out/$name.$mode.txt" 2>"$log" || { cat "$log"; return 1; }
    else
      "$runner" --kernels "$kernels" --pack packed/qwen4-35b-a3b-mlx-4bit --prompt "$prompt" \
        --profile-decode --dump-generated-ids "$@" >"$out/$name.$mode.txt" 2>"$log" || { cat "$log"; return 1; }
    fi
    grep '^generated_ids:' "$log" >"$out/$name.$mode.ids"
    grep '^prompt_tokens=' "$log"
  done
  grep -Eq 'mtp_batches=[1-9][0-9]* ' "$out/$name.mtp.log"
  awk '/^mtp_batch=/ { if ($0 !~ / wait_calls=41 /) exit 1 }' "$out/$name.mtp.log"
  cmp "$out/$name.plain.ids" "$out/$name.mtp.ids"
  cmp "$out/$name.plain.txt" "$out/$name.mtp.txt"
  echo "PASS $name: $(awk '{print NF-1}' "$out/$name.mtp.ids") identical greedy token IDs"
}
check_prompt sky '请用中文解释为什么天空在白天通常是蓝色的，至少写一百字，只输出正文。' --tokens 40 --ignore-eos
grep -Eq 'generated=40 .*mtp_accepted=[1-9][0-9]* ' "$out/sky.mtp.log"
grep -Eq '^mtp_batch=.* k=1 ' "$out/sky.mtp.log"
check_prompt short '只回答一个数字：3 + 4 等于几？' --tokens 16
grep -Eq 'generated=1 ' "$out/short.mtp.log"
check_prompt pair '请用中文解释为什么天空在白天通常是蓝色的，至少写一百字，只输出正文。' --tokens 40 --ignore-eos --mtp-draft 1
grep -Eq 'generated=40 ' "$out/pair.mtp.log"
grep -Eq '^mtp_batch=.* k=1 ' "$out/pair.mtp.log"
grep -Eq '^mtp_batch=.* k=2 ' "$out/pair.mtp.log"
# Both runs verify a batch that extends past the original 64-token limit.
for name in sky pair; do
  awk -F '[ =]' '/^mtp_batch=/ { end=$4+$8 } END { exit !(end>64) }' "$out/$name.mtp.log"
done
