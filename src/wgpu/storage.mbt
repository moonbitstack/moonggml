// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Device-resident tensor storage backed by a `@moonwgpu.Buffer`.
pub struct WgpuStorage {
  buf : @moonwgpu.Buffer
  len : Int32
}

///|
pub fn WgpuStorage::new(
  buf~ : @moonwgpu.Buffer,
  byte_len~ : Int32,
) -> WgpuStorage {
  { buf, len: byte_len, }
}

///|
pub fn WgpuStorage::buffer(self : WgpuStorage) -> @moonwgpu.Buffer {
  self.buf
}

///|
pub impl @tensor.Storage for WgpuStorage with fn byte_len(self) {
  self.len
}

///|
pub impl @tensor.Storage for WgpuStorage with fn host_image(_self) {
  None
}

///|
pub impl @tensor.Storage for WgpuStorage with fn device_kind(_self) {
  @tensor.Wgpu
}

///|
/// Byte range `[offset, offset + len)` describing one chunk of a buffer split
/// to respect a device's `max_storage_buffer_binding_size` limit.
pub(all) struct BufferChunk {
  index : Int32
  offset : Int64
  len : Int64
}

///|
/// Splits a logical buffer of `total_bytes` into contiguous chunks no larger
/// than `max_binding_bytes` (default `128 MiB` browser WebGPU limit).
pub fn plan_buffer_chunks(
  total_bytes : Int64,
  max_binding_bytes~ : Int64 = 134217728L,
) -> Array[BufferChunk] raise @tensor.Refused {
  if total_bytes < 0L {
    raise @tensor.Refused(
      "total_bytes must be non-negative, got \{total_bytes}",
    )
  }
  if max_binding_bytes < 1L {
    raise @tensor.Refused(
      "max_binding_bytes must be positive, got \{max_binding_bytes}",
    )
  }
  let chunks : Array[BufferChunk] = []
  let mut off = 0L
  let mut idx = 0
  while off < total_bytes {
    let rem = total_bytes - off
    let len = if rem < max_binding_bytes { rem } else { max_binding_bytes }
    chunks.push({ index: idx, offset: off, len, })
    off = off + len
    idx = idx + 1
  }
  chunks
}
