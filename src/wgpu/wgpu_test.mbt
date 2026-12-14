// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn make_mem_wgpu() -> @wgpu.Wgpu raise {
  let mem = @memory.Backend::new()
  let device = @moonwgpu.Instance::new(backend=mem)
    .request_adapter()
    .request_device()
  @wgpu.Wgpu::new(device, adapter_name="memory-hal")
}

///|
test "WgpuStorage, alloc, upload, read_back and supports_op on Memory HAL" {
  let gpu = make_mem_wgpu()
  let backend : &@backend.Backend = gpu
  assert_eq(backend.name(), "wgpu")
  assert_eq(backend.supports_op(@graph.Add), true)
  assert_eq(backend.supports_op(@graph.MulMat), true)
  assert_eq(backend.supports_op(@graph.ArgMax), false)

  let t = @tensor.Tensor::new(dtype=@tensor.F32, ne=[4], name="v")
  backend.alloc(t)
  match t.storage() {
    Some(s) => {
      assert_eq(s.device_kind(), @tensor.Wgpu)
      assert_eq(s.host_image() is None, true)
    }
    None => fail("expected WgpuStorage")
  }
  let src = @tensor.Tensor::from_f32(ne=[4], data=[1.0F, -2.0F, 3.5F, 4.0F])
  backend.upload(t, src.bytes())
  assert_eq(backend.read_back(t), src.bytes())
}

///|
test "Sched::split partitions [wgpu, cpu] across supported and CPU-only ops" {
  let gpu : &@backend.Backend = make_mem_wgpu()
  let cpu : &@backend.Backend = @cpu.cpu
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 2], data=Array::make(8, 1.0F)),
  )
  let h = ctx.scale(x, scale=2.0F)
  let s = ctx.silu(h)
  let a = ctx.argmax(s)
  let _ = ctx.output(a)

  let sched = @sched.Sched::new(backends=[gpu, cpu], planner=@plan.fresh)
  let slices = sched.split(graph=ctx.graph())
  assert_eq(slices.length(), 2)
  assert_eq(slices[0].backend().name(), "wgpu")
  assert_eq(slices[0].len(), 1)
  assert_eq(slices[1].backend().name(), "cpu")
  assert_eq(slices[1].len(), 2)
}

///|
test "emit_spirv succeeds for elementwise and gemm specs" {
  let e_spec = @moontile.elementwise_spec("t_sub", @kernel.Sub, 6, block=64)
  assert_true(@tile_wgpu.emit_spirv(e_spec).length() > 0)
  let g_spec = @moontile.gemm_spec(
    "t_gemm",
    m=2,
    n=3,
    k=4,
    block_m=1,
    block_n=1,
  )
  assert_true(@tile_wgpu.emit_spirv(g_spec).length() > 0)
}
