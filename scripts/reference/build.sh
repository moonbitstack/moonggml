#!/usr/bin/env bash
# Copyright 2026 Leo Cheng
# SPDX-License-Identifier: Apache-2.0
#
# Builds the reference program: the pinned reference implementation's ggml plus
# the program next to this file that computes every operation this library
# implements.
#
# The reference is pinned by tag so the vectors a release carries can be rebuilt
# from the same source. Nothing here is part of the library.
set -euo pipefail

tag=b12651
here=$(cd "$(dirname "$0")" && pwd)
work="$here/.work"
source_dir="${GGML_SOURCE_DIR:-$work/ggml}"
build="$work/build"

if [ ! -d "$source_dir" ]; then
  echo "fetching the reference implementation at $tag" >&2
  rm -rf "$work/llama.cpp" "$work/ggml"
  mkdir -p "$work"
  git clone --depth 1 --branch "$tag" --filter=blob:none --sparse \
    https://github.com/ggml-org/llama.cpp "$work/llama.cpp" >&2
  git -C "$work/llama.cpp" sparse-checkout set ggml >&2
  cp -r "$work/llama.cpp/ggml" "$work/ggml"
  source_dir="$work/ggml"
fi

cmake -S "$here" -B "$build" -DGGML_SOURCE_DIR="$source_dir" -DCMAKE_BUILD_TYPE=Release >&2
cmake --build "$build" -j "$(getconf _NPROCESSORS_ONLN)" >&2
echo "$build/reference"
