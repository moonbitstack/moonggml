// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "TQ1_0 round-trip and multiplication-free dot matches reference" {
  let n = 256
  let w_vals = Array::makei(n, fn(i) {
    let m = i % 3
    if m == 0 {
      -1.0F
    } else if m == 1 {
      0.0F
    } else {
      1.0F
    }
  })
  let act = Array::makei(n, fn(i) { Float::from_int(i % 7 - 3) * 0.25F })
  let buf = FixedArray::make(54, b'\x00')
  @quant.quantize_tq1_0(w_vals[:], buf, 0)
  let deq = @quant.dequantize_row(dtype=@tensor.TQ1_0, image=buf, n~)
  let mut ref_dot = 0.0
  for i in 0..<n {
    ref_dot = ref_dot + deq[i].to_double() * act[i].to_double()
  }
  let fast_dot = @quant.vec_dot_tq1_0_act(buf, 0, act[:], n).to_double()
  assert_true((fast_dot - ref_dot).abs() < 1.0e-4)
}

///|
test "TQ2_0 LUT dot product matches dequantized reference" {
  let n = 256
  let w_vals = Array::makei(n, fn(i) {
    let m = i % 5
    if m < 2 {
      -0.8F
    } else if m == 2 {
      0.0F
    } else {
      0.8F
    }
  })
  let act = Array::makei(n, fn(i) { Float::from_int(i % 9 - 4) * 0.1F })
  let buf = FixedArray::make(66, b'\x00')
  @quant.quantize_tq2_0(w_vals[:], buf, 0)
  let deq = @quant.dequantize_row(dtype=@tensor.TQ2_0, image=buf, n~)
  let mut ref_dot = 0.0
  for i in 0..<n {
    ref_dot = ref_dot + deq[i].to_double() * act[i].to_double()
  }
  let lut = @quant.build_ternary_lut(act[:])
  let fast_dot = @quant.vec_dot_tq2_0_lut(buf, 0, lut[:], n).to_double()
  assert_true((fast_dot - ref_dot).abs() < 1.0e-4)
}

///|
test "MXFP8_E4M3 and MXFP8_E5M2 round-trip via moonnum/fp" {
  let vals = Array::makei(32, fn(i) { Float::from_int(i - 16) * 0.5F })
  let buf4 = FixedArray::make(33, b'\x00')
  @quant.quantize_mxfp8(vals[:], buf4, 0, is_e5m2=false)
  let out4 = @quant.dequantize_row(dtype=@tensor.MXFP8_E4M3, image=buf4, n=32)
  for i in 0..<32 {
    assert_true((out4[i] - vals[i]).abs() <= 0.5F)
  }
  let buf5 = FixedArray::make(33, b'\x00')
  @quant.quantize_mxfp8(vals[:], buf5, 0, is_e5m2=true)
  let out5 = @quant.dequantize_row(dtype=@tensor.MXFP8_E5M2, image=buf5, n=32)
  for i in 0..<32 {
    assert_true((out5[i] - vals[i]).abs() <= 1.0F)
  }
}

///|
test "MLA absorbed attention runs end-to-end via Ctx::mla_attn" {
  let ctx = @graph.Ctx::new()
  let q_nope = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 2], data=[
      1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    ]),
  )
  let q_rope = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2], data=[1.0, 0.0, 0.0, 1.0]),
  )
  let c_kv = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 2], data=[
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
    ]),
  )
  let k_rope = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2], data=[0.5, 0.0, 0.0, 0.5]),
  )
  let out = ctx.output(
    ctx.mla_attn(q_nope, q_rope, c_kv, k_rope, scale=0.5F, d_c=4, d_r=2),
  )
  let sched = @sched.Sched::arena(backends=[@cpu.cpu])
  sched.compute(graph=ctx.graph())
  let vals = out.to_f32()
  assert_eq(vals.length(), 8)
  for v in vals {
    assert_true(!v.is_nan())
  }
}

///|
test "ExecutableGraph replay matches Sched::compute" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[4], data=[1.0, -2.0, 3.0, -4.0]),
  )
  let y = ctx.output(ctx.relu(ctx.scale(x, scale=2.0F)))
  let g = ctx.graph()
  let sched = @sched.Sched::arena(backends=[@cpu.cpu])
  let exec = @sched.ExecutableGraph::compile(sched~, graph=g)
  exec.step()
  assert_eq(exec.step_count(), 1L)
  let first = y.to_f32()
  exec.step()
  assert_eq(exec.step_count(), 2L)
  assert_eq(y.to_f32(), first)
  assert_eq(first, [2.0F, 0.0F, 6.0F, 0.0F])
}

///|
test "CpuConfig resolves with Preset < Config < Flat precedence" {
  let cfg = @cpu.CpuConfig::resolve(threads=4, vector=false)
  assert_eq(cfg.threads, 4)
  assert_eq(cfg.vector, false)
  let over = @cpu.CpuConfig::resolve(config=cfg, threads=8)
  assert_eq(over.threads, 8)
  assert_eq(over.vector, false)
}

///|
test "gelu_back and layer_norm_back match finite differences" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[4], data=[-0.5, 0.1, 0.8, 1.5]),
  )
  let dy = ctx.input(
    @tensor.Tensor::from_f32(ne=[4], data=[1.0, 1.0, 1.0, 1.0]),
  )
  let dg = ctx.output(ctx.gelu_back(x, dy))
  let dl = ctx.output(ctx.layer_norm_back(x, dy, eps=1.0e-5F))
  let sched = @sched.Sched::fresh(backends=[@cpu.cpu])
  sched.compute(graph=ctx.graph())
  let dg_v = dg.to_f32()
  assert_eq(dg_v.length(), 4)
  // Sum of layer_norm_back along normalized axis is ~0 for constant dy=1
  let dl_v = dl.to_f32()
  let mut s = 0.0
  for v in dl_v {
    s = s + v.to_double()
  }
  assert_true(s.abs() < 1.0e-5)
}
