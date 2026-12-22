// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "lowbit codecs: TQ2_0, FP8 E4M3/E5M2, MXFP4 round-trip and vec_dot" {
  // TQ2_0 round-trip on ternary {-1, 0, +1} * 0.5
  let vals = Array::makei(256, fn(i) {
    match i % 3 {
      0 => -0.5F
      1 => 0.0F
      _ => 0.5F
    }
  })
  let tq_buf = FixedArray::make(66, b'\x00')
  @quant.quantize_tq2_0(vals[:], tq_buf, 0)
  let tq_out = FixedArray::make(256, 0.0F)
  @quant.dequantize_tq2_0(tq_buf, 0, tq_out, 0, 256)
  for i in 0..<256 {
    if vals[i] > 0.0F {
      assert_true(tq_out[i] > 0.0F)
    } else if vals[i] < 0.0F {
      assert_true(tq_out[i] < 0.0F)
    } else {
      assert_eq(tq_out[i], 0.0F)
    }
  }
  // FP8 E4M3 and E5M2 exact values
  let b4 = @quant.f32_to_f8_e4m3(1.5F)
  assert_true((@quant.f8_e4m3_to_f32(b4) - 1.5F).abs() < 1.0e-5F)
  let b5 = @quant.f32_to_f8_e5m2(-4.0F)
  assert_true((@quant.f8_e5m2_to_f32(b5) + 4.0F).abs() < 1.0e-5F)
  // MXFP4 round-trip
  let mx_vals = Array::makei(32, fn(i) { Float::from_int(i % 7 - 3) })
  let mx_buf = FixedArray::make(17, b'\x00')
  @quant.quantize_mxfp4(mx_vals[:], mx_buf, 0)
  let mx_out = FixedArray::make(32, 0.0F)
  @quant.dequantize_mxfp4(mx_buf, 0, mx_out, 0, 32)
  for i in 0..<32 {
    assert_true((mx_out[i] - mx_vals[i]).abs() <= 0.5F)
  }
  // vec_dot Q8_0 x Q8_0 and Q4_0 x Q8_0 vs dequantized F32 reference
  let a = Array::makei(64, fn(i) { Float::from_int(i % 11 - 5) * 0.25F })
  let b = Array::makei(64, fn(i) { Float::from_int(i % 9 - 4) * 0.2F })
  let q8a = FixedArray::make(68, b'\x00')
  let q8b = FixedArray::make(68, b'\x00')
  let q4a = FixedArray::make(36, b'\x00')
  @quant.quantize_into(dtype=@tensor.Q8_0, values=a[:], image=q8a)
  @quant.quantize_into(dtype=@tensor.Q8_0, values=b[:], image=q8b)
  @quant.quantize_into(dtype=@tensor.Q4_0, values=a[:], image=q4a)
  let mut ref_dot = 0.0
  for i in 0..<64 {
    ref_dot = ref_dot + a[i].to_double() * b[i].to_double()
  }
  let d88 = @quant.vec_dot_q8_0_q8_0(q8a, 0, q8b, 0, 64)
  assert_true((d88.to_double() - ref_dot).abs() < 0.08)
  let d48 = @quant.vec_dot_q4_0_q8_0(q4a, 0, q8b, 0, 64)
  assert_true((d48.to_double() - ref_dot).abs() < 0.6)
  // imatrix weighted Q4_0 reduces weighted MSE when outlier weight is huge
  let vals_im = Array::makei(32, fn(i) { if i == 0 { 10.0F } else { 0.5F } })
  let w_im = Array::makei(32, fn(i) { if i == 0 { 1.0F } else { 1000.0F } })
  let im_buf = FixedArray::make(18, b'\x00')
  let unif_buf = FixedArray::make(18, b'\x00')
  @quant.quantize_with_imatrix(
    dtype=@tensor.Q4_0,
    values=vals_im[:],
    weights=w_im[:],
    image=im_buf,
  )
  @quant.quantize_into(dtype=@tensor.Q4_0, values=vals_im[:], image=unif_buf)
  let dec_im = @quant.dequantize_row(dtype=@tensor.Q4_0, image=im_buf, n=32)
  let dec_un = @quant.dequantize_row(dtype=@tensor.Q4_0, image=unif_buf, n=32)
  let mut e_im = 0.0
  let mut e_un = 0.0
  for i in 0..<32 {
    let di = vals_im[i].to_double() - dec_im[i].to_double()
    let du = vals_im[i].to_double() - dec_un[i].to_double()
    e_im = e_im + w_im[i].to_double() * di * di
    e_un = e_un + w_im[i].to_double() * du * du
  }
  assert_true(e_im <= e_un + 1.0e-6)
}

///|
test "GM12/GM13/GM14/GM15/GM16/GM21: MoE, set_rows, rope2d, paged flash_attn, ssm, conv, backward" {
  let ctx = @graph.Ctx::new()
  // set_rows
  let tbl = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 3], data=[
      0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F,
    ]),
  )
  let upd = ctx.input(@tensor.Tensor::from_f32(ne=[2, 1], data=[7.0F, 9.0F]))
  let rids = ctx.input(@tensor.Tensor::from_i32(ne=[1], data=[1]))
  let tbl_out = ctx.output(ctx.set_rows(tbl, upd, rids))

  // mul_mat_id (2 experts of [2, 2], 1 token selecting expert 1)
  let exps = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2, 2], data=[
      1.0F, 0.0F, 0.0F, 1.0F, 2.0F, 0.0F, 0.0F, 3.0F,
    ]),
  )
  let mx = ctx.input(@tensor.Tensor::from_f32(ne=[2, 1, 1], data=[4.0F, 5.0F]))
  let eids = ctx.input(@tensor.Tensor::from_i32(ne=[1, 1], data=[1]))
  let moe_out = ctx.output(ctx.mul_mat_id(exps, mx, eids))

  // clamp & where_
  let cv = ctx.input(
    @tensor.Tensor::from_f32(ne=[4], data=[-5.0F, 0.5F, 2.0F, 10.0F]),
  )
  let cl_out = ctx.output(ctx.clamp(cv, lo=0.0F, hi=1.0F))
  let cond = ctx.input(
    @tensor.Tensor::from_f32(ne=[4], data=[1.0F, -1.0F, 1.0F, 0.0F]),
  )
  let wh_a = ctx.input(
    @tensor.Tensor::from_f32(ne=[4], data=[10.0F, 20.0F, 30.0F, 40.0F]),
  )
  let wh_b = ctx.input(
    @tensor.Tensor::from_f32(ne=[4], data=[1.0F, 2.0F, 3.0F, 4.0F]),
  )
  let wh_out = ctx.output(ctx.where_(cond, wh_a, wh_b))

  // rope_2d
  let r2_in = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 1, 1, 1], data=[1.0F, 0.0F, 0.0F, 1.0F]),
  )
  let r2_pos = ctx.input(@tensor.Tensor::from_i32(ne=[2, 1], data=[0, 0]))
  let r2_out = ctx.output(
    ctx.rope_2d(r2_in, r2_pos, cfg={ ..@graph.rope, n_dims: 4, }),
  )

  // conv_2d (3x3 input, 2x2 kernel of ones -> sum of each 2x2 patch)
  let img = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 3, 1], data=[
      1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F,
    ]),
  )
  let ker = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2, 1, 1], data=[1.0F, 1.0F, 1.0F, 1.0F]),
  )
  let c2_out = ctx.output(ctx.conv_2d(img, ker))
  let p2_out = ctx.output(ctx.pool_2d(img, kernel=2, stride=1, is_max=true))

  // ssm_conv + ssm_scan
  let sx = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 1], data=[1.0F, 2.0F, 3.0F]),
  )
  let sw = ctx.input(@tensor.Tensor::from_f32(ne=[2, 1], data=[1.0F, 1.0F]))
  let sc_out = ctx.output(ctx.ssm_conv(sx, sw))
  let sdt = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 1], data=[1.0F, 1.0F, 1.0F]),
  )
  let sa = ctx.input(@tensor.Tensor::from_f32(ne=[1, 1], data=[0.0F]))
  let sb = ctx.input(
    @tensor.Tensor::from_f32(ne=[1, 3], data=[1.0F, 1.0F, 1.0F]),
  )
  let sc = ctx.input(
    @tensor.Tensor::from_f32(ne=[1, 3], data=[1.0F, 1.0F, 1.0F]),
  )
  let ss_out = ctx.output(ctx.ssm_scan(sx, sdt, sa, sb, sc))

  // cross_entropy_loss & silu_back & softmax_back & rms_norm_back
  let logits = ctx.input(@tensor.Tensor::from_f32(ne=[2, 1], data=[0.0F, 0.0F]))
  let tgt = ctx.input(@tensor.Tensor::from_i32(ne=[1], data=[0]))
  let ce_out = ctx.output(ctx.cross_entropy_loss(logits, tgt))
  let sb_x = ctx.input(@tensor.Tensor::from_f32(ne=[1], data=[0.0F]))
  let sb_dy = ctx.input(@tensor.Tensor::from_f32(ne=[1], data=[2.0F]))
  let silu_b = ctx.output(ctx.silu_back(sb_x, sb_dy))
  let sm_p = ctx.input(@tensor.Tensor::from_f32(ne=[2], data=[0.5F, 0.5F]))
  let sm_dy = ctx.input(@tensor.Tensor::from_f32(ne=[2], data=[1.0F, 0.0F]))
  let sm_b = ctx.output(ctx.softmax_back(sm_p, sm_dy))
  let rn_x = ctx.input(@tensor.Tensor::from_f32(ne=[2], data=[1.0F, 1.0F]))
  let rn_dy = ctx.input(@tensor.Tensor::from_f32(ne=[2], data=[1.0F, -1.0F]))
  let rn_b = ctx.output(ctx.rms_norm_back(rn_x, rn_dy, eps=0.0F))

  let sched = @sched.Sched::fresh(backends=[@cpu.cpu])
  sched.compute(graph=ctx.graph())

  assert_eq(tbl_out.to_f32(), [0.0F, 0.0F, 7.0F, 9.0F, 0.0F, 0.0F])
  assert_eq(moe_out.to_f32(), [8.0F, 15.0F])
  assert_eq(cl_out.to_f32(), [0.0F, 0.5F, 1.0F, 1.0F])
  assert_eq(wh_out.to_f32(), [10.0F, 2.0F, 30.0F, 4.0F])
  assert_eq(r2_out.to_f32(), [1.0F, 0.0F, 0.0F, 1.0F])
  assert_eq(c2_out.to_f32(), [12.0F, 16.0F, 24.0F, 28.0F])
  assert_eq(p2_out.to_f32(), [5.0F, 6.0F, 8.0F, 9.0F])
  assert_eq(sc_out.to_f32(), [1.0F, 3.0F, 5.0F])
  assert_eq(ss_out.to_f32(), [1.0F, 3.0F, 6.0F])
  assert_true((ce_out.to_f32()[0].to_double() - @math.ln(2.0)).abs() < 1.0e-5)
  assert_true((silu_b.to_f32()[0] - 1.0F).abs() < 1.0e-5F)
  assert_true((sm_b.to_f32()[0] - 0.25F).abs() < 1.0e-5F)
  assert_true((sm_b.to_f32()[1] + 0.25F).abs() < 1.0e-5F)
  assert_true((rn_b.to_f32()[0] - 1.0F).abs() < 1.0e-5F)
  assert_true((rn_b.to_f32()[1] + 1.0F).abs() < 1.0e-5F)

  // Paged flash_attn matches non-contiguous physical block order [1, 0].
  let paged = @cpu.flash_attn_paged(
    q=[1.0F, 0.0F],
    k_blocks=[[0.0F, 1.0F, 0.0F, 0.0F], [1.0F, 0.0F, 0.5F, 0.5F]],
    v_blocks=[[0.0F, 10.0F, 0.0F, 0.0F], [2.0F, 0.0F, 4.0F, 4.0F]],
    block_table=[1, 0],
    block_size=2,
    n_tokens=3,
    head_dim=2,
    scale=1.0F,
  )
  let s0 = @math.exp(1.0)
  let s1 = @math.exp(0.5)
  let s2 = @math.exp(0.0)
  let den = s0 + s1 + s2
  let exp_v0 = (s0 * 2.0 + s1 * 4.0 + s2 * 0.0) / den
  let exp_v1 = (s0 * 0.0 + s1 * 4.0 + s2 * 10.0) / den
  assert_true((paged[0].to_double() - exp_v0).abs() < 1.0e-5)
  assert_true((paged[1].to_double() - exp_v1).abs() < 1.0e-5)
}
