#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
xcrun -sdk macosx metal -std=metal3.1 -fno-fast-math -c src/qwen4_kernels.metal -o build/qwen4.air
xcrun -sdk macosx metallib build/qwen4.air -o build/qwen4.metallib
xcrun -sdk macosx clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra \
  -framework Foundation -framework Metal -framework Accelerate src/qwen4_runner.mm -o build/qwen4-runner
