// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "plan_buffer_chunks splits >128 MiB logical buffers cleanly" {
  let chunks = @wgpu.plan_buffer_chunks(300L * 1024L * 1024L)
  assert_eq(chunks.length(), 3)
  assert_eq(chunks[0].offset, 0L)
  assert_eq(chunks[0].len, 134217728L)
  assert_eq(chunks[1].offset, 134217728L)
  assert_eq(chunks[2].offset, 268435456L)
  assert_eq(chunks[2].len, 46137344L)
}
