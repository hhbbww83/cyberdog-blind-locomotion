#!/usr/bin/env bash
# Run inside the CyberDog cross toolchain with a prebuilt target dependency prefix.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
deps="${1:?Pass an absolute target dependency prefix}"
out="${2:-build-arm64}"
ort="${ORT_ROOT:-$deps/onnxruntime}"
cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN_FILE:-/usr/xcc/aarch64-openwrt-linux-gnu/Toolchain.cmake}" \
  -DCMAKE_PREFIX_PATH="$deps" -DTBB_DIR="$deps/lib/cmake/TBB" \
  -DYAML_INCLUDE="$deps/include" -DYAML_LIB="$deps/lib/libyaml-cpp.so" \
  -DORT_INCLUDE="$ort/include/onnxruntime/core/session" -DORT_LIB="$ort/lib/libonnxruntime.so"
cmake --build "$out" --target cyberdog -- -j4
