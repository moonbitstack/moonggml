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
