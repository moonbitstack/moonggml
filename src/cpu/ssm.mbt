// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// State-space model (Mamba-1/2) kernels: causal short depthwise convolution
// (`ssm_conv`) and selective state recurrence scan (`ssm_scan`).

///|
/// Causal 1D depthwise convolution over `x[seq, d_inner]` with `w[k, d_inner]`.
fn run_ssm_conv(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let x = src[0]
  let w = src[1]
  let dst = node.dst()
  let xi = x.image()
  let wi = w.image()
  let di = dst.image()
  let x_off = x.byte_offset() / 4
  let w_off = w.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let seq = x.dim(0)
  let d_inner = x.dim(1)
  let k = w.dim(0)
  for c in 0..<d_inner {
    for t in 0..<seq {
      let mut acc = 0.0
      for j in 0..<k {
        let src_t = t - (k - 1) + j
        if src_t >= 0 {
          acc = acc +
            @tensor.read_f32_at(xi, x_off + c * seq + src_t).to_double() *
            @tensor.read_f32_at(wi, w_off + c * k + j).to_double()
        }
      }
      @tensor.write_f32_at(di, d_off + c * seq + t, Float::from_double(acc))
    }
  }
}

///|
/// Selective state-space recurrence:
/// `h[c, s] = exp(dt[t, c] * a[s, c]) * h[c, s] + dt[t, c] * b[s, t] * x[t, c]`
/// `y[t, c] = sum_s c[s, t] * h[c, s]`.
fn run_ssm_scan(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let x = src[0]
  let dt = src[1]
  let a = src[2]
  let b = src[3]
  let c_ten = src[4]
  let dst = node.dst()
  let xi = x.image()
  let dti = dt.image()
  let ai = a.image()
  let bi = b.image()
  let ci = c_ten.image()
  let di = dst.image()
  let x_off = x.byte_offset() / 4
  let dt_off = dt.byte_offset() / 4
  let a_off = a.byte_offset() / 4
  let b_off = b.byte_offset() / 4
  let c_off = c_ten.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let seq = x.dim(0)
  let d_inner = x.dim(1)
  let d_state = a.dim(0)
  let state = FixedArray::make(d_state, 0.0)
  for ch in 0..<d_inner {
    for s in 0..<d_state {
      state[s] = 0.0
    }
    for t in 0..<seq {
      let dt_val = @tensor.read_f32_at(dti, dt_off + ch * seq + t).to_double()
      let x_val = @tensor.read_f32_at(xi, x_off + ch * seq + t).to_double()
      let mut y_val = 0.0
      for s in 0..<d_state {
        let a_val = @tensor.read_f32_at(ai, a_off + ch * d_state + s).to_double()
        let b_val = @tensor.read_f32_at(bi, b_off + t * d_state + s).to_double()
        let c_val = @tensor.read_f32_at(ci, c_off + t * d_state + s).to_double()
        let da = @math.exp(dt_val * a_val)
        state[s] = da * state[s] + dt_val * b_val * x_val
        y_val = y_val + c_val * state[s]
      }
      @tensor.write_f32_at(di, d_off + ch * seq + t, Float::from_double(y_val))
    }
  }
}
