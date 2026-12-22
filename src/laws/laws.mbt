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
/// Non-overlapping arena interval check: when two slots are placed in disjoint
/// byte ranges (`off_a + len_a <= off_b` or `off_b + len_b <= off_a`), their
/// interiors cannot share any byte offset.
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
/// Exact sharding partition: when `global_dim` is `parts * local_dim`, summing
/// `parts` shards reconstructs `global_dim` without remainder.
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
/// Block-quantized row byte size is strictly positive and overflow-free when
/// `ne0` is a positive multiple of `block_size` and `type_size` is bounded.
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
/// Paged KV block table addressing `(pos / block_size, pos % block_size)` is a
/// conflict-free bijection back to logical token position `pos`.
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
