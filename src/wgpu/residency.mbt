// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Zero-host-copy residency bridge built on `@moonwgpu/interop.SharedBufferHandle`
// and `@moonwgpu/alloc.SlabAllocator` for WebGPU <-> WebNN/NPU hand-off.

///|
/// Three-layer `@moonknob`-arbitrated configuration for the WebGPU backend.
#derive(Eq)
pub(all) struct WgpuConfig {
  block_size : Int32
  slab_bytes : Int32
  prefer_subgroups : Bool
}

///|
pub let default_wgpu_config : WgpuConfig = {
  block_size: 64,
  slab_bytes: 16777216,
  prefer_subgroups: true,
}

///|
/// Resolves `WgpuConfig` using `@moonknob.Merge` (`Preset < Config < Flat`).
#callsite(autofill(loc))
pub fn WgpuConfig::resolve(
  config? : WgpuConfig,
  block_size? : Int32,
  slab_bytes? : Int32,
  prefer_subgroups? : Bool,
  wins~ : @moonknob.Wins = @moonknob.Extra,
  loc~ : SourceLoc,
) -> WgpuConfig {
  ignore(loc)
  let m = @moonknob.Merge::new(wins)
  let base = match config {
    Some(c) => c
    None => default_wgpu_config
  }
  {
    block_size: m.pick("block_size", base.block_size, block_size),
    slab_bytes: m.pick("slab_bytes", base.slab_bytes, slab_bytes),
    prefer_subgroups: m.pick(
      "prefer_subgroups",
      base.prefer_subgroups,
      prefer_subgroups,
    ),
  }
}

///|
/// Exports a `WgpuStorage` buffer as a zero-copy `@interop.SharedBufferHandle`.
pub fn WgpuStorage::export_shared(
  self : WgpuStorage,
  backing? : @interop.SharedBacking,
  byte_offset~ : Int64 = 0L,
) -> @interop.SharedBufferHandle {
  let id = self.buf.id()
  let resolved_backing = match backing {
    Some(b) => b
    None => @interop.WebGpuBuffer(id=id.0)
  }
  let handle = @interop.SharedBufferHandle::new(
    buffer=id,
    backing=resolved_backing,
    byte_length=self.len.to_int64(),
    byte_offset~,
    usage=self.buf.usage(),
  )
  let _ = handle.mark_exported()
  handle
}

///|
/// Tracks sub-allocated slabs of GPU memory to minimize `create_buffer` churn.
pub struct SlabPool {
  allocator : @alloc.SlabAllocator
}

///|
/// Creates a `SlabPool` with default slab size (`16 MiB`).
pub fn SlabPool::new(slab_size~ : Int32 = 16777216) -> SlabPool {
  { allocator: @alloc.SlabAllocator::new(slab_size~), }
}

///|
/// Sub-allocates an aligned slice of `size` bytes from the pool.
pub fn SlabPool::alloc(
  self : SlabPool,
  size~ : Int32,
  alignment~ : Int32 = 256,
) -> @alloc.SlabSlice? {
  self.allocator.alloc(size~, alignment~)
}

///|
/// Releases a previously allocated slice back to the pool.
pub fn SlabPool::free(self : SlabPool, slice : @alloc.SlabSlice) -> Bool {
  self.allocator.free(slice)
}

///|
/// Number of backing slabs currently created.
pub fn SlabPool::slab_count(self : SlabPool) -> Int32 {
  self.allocator.slab_count()
}

///|
/// Total bytes currently in use across all slabs.
pub fn SlabPool::used_bytes(self : SlabPool) -> Int32 {
  self.allocator.used_bytes()
}

///|
/// Total capacity across all slabs in bytes.
pub fn SlabPool::total_capacity(self : SlabPool) -> Int32 {
  self.allocator.total_capacity()
}
