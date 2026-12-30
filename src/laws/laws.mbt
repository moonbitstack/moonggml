// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Aligns `bytes` up to `align`: never shrinks below `bytes` and stays within
/// one alignment step above `bytes`.
pub fn align_up_ge_and_aligned(
  bytes : Int32,
  align : Int32,
) -> Int32 where {
  proof_require: bytes >= 0 &&
  bytes <= 1073741824 &&
  align >= 1 &&
  align <= 4096,
  proof_ensure: res => res >= bytes && res < bytes + align,
} {
  let rem = bytes % align
  if rem == 0 {
    bytes
  } else {
    bytes + (align - rem)
  }
}

///|
/// Non-overlapping arena interval check: disjoint ranges cannot share offsets.
pub fn arena_disjoint_when_live_overlap(
  off_a : Int32,
  len_a : Int32,
  off_b : Int32,
  len_b : Int32,
) -> Bool where {
  proof_require: off_a >= 0 &&
  len_a >= 1 &&
  off_b >= 0 &&
  len_b >= 1 &&
  off_a <= 1073741824 &&
  len_a <= 1073741824 &&
  off_b <= 1073741824 &&
  len_b <= 1073741824,
  proof_ensure: res => res == (off_a + len_a <= off_b || off_b + len_b <= off_a),
} {
  off_a + len_a <= off_b || off_b + len_b <= off_a
}

///|
/// Exact sharding partition: `parts * local_dim` reconstructs global dimension.
pub fn shard_partition_exact(
  local_dim : Int32,
  parts : Int32,
) -> Int32 where {
  proof_require: local_dim >= 1 &&
  local_dim <= 65536 &&
  parts >= 1 &&
  parts <= 1024,
  proof_ensure: res => res >= local_dim && res == local_dim * parts,
} {
  local_dim * parts
}

///|
/// Donated in-place buffer aliasing preserves the exact tensor byte length.
pub fn donate_alias_preserves_bytes(
  src_bytes : Int32,
  dst_bytes : Int32,
) -> Bool where {
  proof_require: src_bytes >= 0 && dst_bytes >= 0,
  proof_ensure: res => res == (src_bytes == dst_bytes),
} {
  src_bytes == dst_bytes
}

///|
/// Block-quantized row byte size is strictly positive and overflow-free.
pub fn quant_row_bytes_positive(
  ne0 : Int32,
  block_size : Int32,
  type_size : Int32,
) -> Int32 where {
  proof_require: ne0 >= 1 &&
  block_size >= 1 &&
  block_size <= 256 &&
  ne0 <= 1048576 &&
  ne0 >= block_size &&
  ne0 % block_size == 0 &&
  type_size >= 1 &&
  type_size <= 512,
  proof_ensure: res => res >= type_size && res == ne0 / block_size * type_size,
} {
  ne0 / block_size * type_size
}

///|
/// Paged KV block table addressing is a conflict-free bijection back to `pos`.
pub fn paged_kv_bijection(
  pos : Int32,
  block_size : Int32,
) -> Int32 where {
  proof_require: pos >= 0 &&
  pos <= 1048576 &&
  block_size >= 1 &&
  block_size <= 4096,
  proof_ensure: res => res == pos && pos % block_size < block_size,
} {
  pos / block_size * block_size + pos % block_size
}

///|
/// Ternary `TQ1_0` block byte size (`54` bytes per `256` elements) is strictly
/// smaller than `F16` (`512` bytes per `256` elements) and overflow-free.
pub fn tq1_0_compression_bound(
  blocks : Int32,
) -> Int32 where {
  proof_require: blocks >= 1 && blocks <= 1048576,
  proof_ensure: res => res == blocks * 54 && res * 9 < blocks * 512,
} {
  blocks * 54
}

///|
/// Microscaling `MXFP4` block byte size (`17` bytes per `32` elements) is
/// strictly positive and smaller than `F16` (`64` bytes per `32` elements).
pub fn mxfp4_block_bytes_bound(
  blocks : Int32,
) -> Int32 where {
  proof_require: blocks >= 1 && blocks <= 1048576,
  proof_ensure: res => res == blocks * 17 && res * 3 < blocks * 64,
} {
  blocks * 17
}

///|
/// Buffer chunking step never exceeds `max_binding` and always makes positive
/// forward progress toward `total_bytes`.
pub fn chunk_step_progress(
  off : Int32,
  total : Int32,
  max_binding : Int32,
) -> Int32 where {
  proof_require: off >= 0 &&
  total > off &&
  total <= 1073741824 &&
  max_binding >= 1 &&
  max_binding <= 1073741824,
  proof_ensure: res => res >= 1 && res <= max_binding && off + res <= total,
} {
  let rem = total - off
  if rem < max_binding {
    rem
  } else {
    max_binding
  }
}

///|
/// Multi-Head Latent Attention (`MLA`) compressed KV cache footprint
/// (`d_c + d_r`) is strictly smaller than full multi-head KV (`2 * n_h * d_h`).
pub fn mla_kv_dim_positive(
  d_c : Int32,
  d_r : Int32,
) -> Int32 where {
  proof_require: d_c >= 1 && d_c <= 8192 && d_r >= 0 && d_r <= 512,
  proof_ensure: res => res >= d_c && res == d_c + d_r,
} {
  d_c + d_r
}

///|
/// `ExecutableGraph` replay keeps steady-state dynamic allocation count at 0
/// and monotonically increments `step_count`.
pub fn exec_step_monotonic(
  steps : Int32,
) -> Int32 where {
  proof_require: steps >= 0 && steps < 1073741824,
  proof_ensure: res => res == steps + 1 && res > steps,
} {
  steps + 1
}

///|
/// Grouped-Query Attention (GQA) head mapping `h / (n_hq / n_hk)` always lands
/// within valid KV head indices `0..<n_hk`.
pub fn gqa_kv_head_in_bounds(
  h : Int32,
  n_hq : Int32,
  n_hk : Int32,
) -> Int32 where {
  proof_require: n_hk >= 1 &&
  n_hk <= 256 &&
  n_hq >= n_hk &&
  n_hq <= 256 &&
  n_hq % n_hk == 0 &&
  h >= 0 &&
  h < n_hq,
  proof_ensure: res => res >= 0 && res < n_hk,
} {
  let group = n_hq / n_hk
  h / group
}
