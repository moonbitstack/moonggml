# Copyright 2026 Leo Cheng
# SPDX-License-Identifier: Apache-2.0
#
# Builds the reference program against the reference implementation's ggml.
# GGML_SOURCE_DIR points at the `ggml` directory of a checked-out reference tree;
# build.sh fetches it at a pinned version.
cmake_minimum_required(VERSION 3.20)
project(moonggml_reference C CXX)

set(GGML_STANDALONE OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(${GGML_SOURCE_DIR} ggml)

add_executable(reference reference.c)
target_link_libraries(reference PRIVATE ggml)
