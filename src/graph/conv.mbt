// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Causal depthwise short convolution for Mamba/SSM blocks.
pub fn Ctx::ssm_conv(
  self : Ctx,
  x : @tensor.Tensor,
  weight : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "ssm_conv")
  need_f32(weight, "ssm_conv")
  self.apply(op=SsmConv, src=[x, weight], ne=x.ne())
}

///|
/// Selective state-space recurrence scan for Mamba-1/2 blocks.
pub fn Ctx::ssm_scan(
  self : Ctx,
  x : @tensor.Tensor,
  dt : @tensor.Tensor,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  c : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "ssm_scan")
  need_f32(dt, "ssm_scan")
  need_f32(a, "ssm_scan")
  need_f32(b, "ssm_scan")
  need_f32(c, "ssm_scan")
  self.apply(op=SsmScan, src=[x, dt, a, b, c], ne=x.ne())
}

///|
/// Unfolds 2D `[w, h, c]` patches into `[kh * kw * c, out_w * out_h]`.
pub fn Ctx::im2col(
  self : Ctx,
  x : @tensor.Tensor,
  kh~ : Int32,
  kw~ : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "im2col")
  let out_w = (x.dim(0) + 2 * pad - kw) / stride + 1
  let out_h = (x.dim(1) + 2 * pad - kh) / stride + 1
  let c = x.dim(2)
  if out_w < 1 || out_h < 1 {
    raise @tensor.Refused("im2col output spatial dimension < 1")
  }
  self.apply(op=Im2Col(kh, kw, stride, pad), src=[x], ne=[
    kw * kh * c,
    out_w * out_h,
  ])
}

///|
/// 1D convolution `x[len, c_in]` * `w[k, c_in, c_out]` -> `[out_len, c_out]`.
pub fn Ctx::conv_1d(
  self : Ctx,
  x : @tensor.Tensor,
  w : @tensor.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  groups~ : Int32 = 1,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "conv_1d")
  need_f32(w, "conv_1d")
  let out_len = (x.dim(0) + 2 * pad - w.dim(0)) / stride + 1
  if out_len < 1 {
    raise @tensor.Refused("conv_1d output length < 1")
  }
  self.apply(op=Conv1d(stride, pad, groups), src=[x, w], ne=[out_len, w.dim(2)])
}

///|
/// 2D convolution `x[w, h, c_in]` * `weight[kw, kh, c_in/g, c_out]`.
pub fn Ctx::conv_2d(
  self : Ctx,
  x : @tensor.Tensor,
  weight : @tensor.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  dilation~ : Int32 = 1,
  groups~ : Int32 = 1,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "conv_2d")
  need_f32(weight, "conv_2d")
  let eff_kw = (weight.dim(0) - 1) * dilation + 1
  let eff_kh = (weight.dim(1) - 1) * dilation + 1
  let out_w = (x.dim(0) + 2 * pad - eff_kw) / stride + 1
  let out_h = (x.dim(1) + 2 * pad - eff_kh) / stride + 1
  if out_w < 1 || out_h < 1 {
    raise @tensor.Refused("conv_2d output spatial dimension < 1")
  }
  self.apply(op=Conv2d(stride, pad, dilation, groups), src=[x, weight], ne=[
    out_w,
    out_h,
    weight.dim(3),
  ])
}

///|
/// 2D pooling (`is_max=true` for max-pool, `false` for avg-pool).
pub fn Ctx::pool_2d(
  self : Ctx,
  x : @tensor.Tensor,
  kernel~ : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  is_max~ : Bool = true,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "pool_2d")
  let out_w = (x.dim(0) + 2 * pad - kernel) / stride + 1
  let out_h = (x.dim(1) + 2 * pad - kernel) / stride + 1
  if out_w < 1 || out_h < 1 {
    raise @tensor.Refused("pool_2d output spatial dimension < 1")
  }
  self.apply(op=Pool2d(kernel, stride, pad, is_max), src=[x], ne=[
    out_w,
    out_h,
    x.dim(2),
  ])
}
