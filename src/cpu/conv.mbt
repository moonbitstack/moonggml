// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Vision and audio convolution/pooling kernels: `im2col`, `conv_1d`, `conv_2d`
// (with stride, padding, dilation, and groups/depthwise), and `pool_2d`.

///|
fn run_im2col(
  node : @graph.Node,
  kh : Int32,
  kw : Int32,
  stride : Int32,
  pad : Int32,
) -> Unit raise @tensor.Refused {
  let x = node.src()[0]
  let dst = node.dst()
  let xi = x.image()
  let di = dst.image()
  let x_off = x.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let w_in = x.dim(0)
  let h_in = x.dim(1)
  let c_in = x.dim(2)
  let out_w = (w_in + 2 * pad - kw) / stride + 1
  let out_h = (h_in + 2 * pad - kh) / stride + 1
  let col_h = kw * kh * c_in
  for oy in 0..<out_h {
    for ox in 0..<out_w {
      let col_idx = oy * out_w + ox
      for c in 0..<c_in {
        for ky in 0..<kh {
          for kx in 0..<kw {
            let iy = oy * stride + ky - pad
            let ix = ox * stride + kx - pad
            let v = if iy >= 0 && iy < h_in && ix >= 0 && ix < w_in {
              @tensor.read_f32_at(xi, x_off + (c * h_in + iy) * w_in + ix)
            } else {
              0.0F
            }
            let row_idx = (c * kh + ky) * kw + kx
            @tensor.write_f32_at(di, d_off + col_idx * col_h + row_idx, v)
          }
        }
      }
    }
  }
}

///|
fn run_conv_1d(
  node : @graph.Node,
  stride : Int32,
  pad : Int32,
  groups : Int32,
) -> Unit raise @tensor.Refused {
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
  let len = x.dim(0)
  let k = w.dim(0)
  let c_in_per_g = w.dim(1)
  let c_out = w.dim(2)
  let c_out_per_g = c_out / groups
  let out_len = dst.dim(0)
  for oc in 0..<c_out {
    let g = oc / c_out_per_g
    for ox in 0..<out_len {
      let mut acc = 0.0
      for ic_l in 0..<c_in_per_g {
        let ic = g * c_in_per_g + ic_l
        for kx in 0..<k {
          let ix = ox * stride + kx - pad
          if ix >= 0 && ix < len {
            acc = acc +
              @tensor.read_f32_at(xi, x_off + ic * len + ix).to_double() *
              @tensor.read_f32_at(wi, w_off + (oc * c_in_per_g + ic_l) * k + kx).to_double()
          }
        }
      }
      @tensor.write_f32_at(
        di,
        d_off + oc * out_len + ox,
        Float::from_double(acc),
      )
    }
  }
}

///|
fn run_conv_2d(
  node : @graph.Node,
  stride : Int32,
  pad : Int32,
  dilation : Int32,
  groups : Int32,
) -> Unit raise @tensor.Refused {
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
  let w_in = x.dim(0)
  let h_in = x.dim(1)
  let kw = w.dim(0)
  let kh = w.dim(1)
  let c_in_per_g = w.dim(2)
  let c_out = w.dim(3)
  let c_out_per_g = c_out / groups
  let out_w = dst.dim(0)
  let out_h = dst.dim(1)
  for oc in 0..<c_out {
    let g = oc / c_out_per_g
    for oy in 0..<out_h {
      for ox in 0..<out_w {
        let mut acc = 0.0
        for ic_l in 0..<c_in_per_g {
          let ic = g * c_in_per_g + ic_l
          for ky in 0..<kh {
            let iy = oy * stride + ky * dilation - pad
            if iy < 0 || iy >= h_in {
              continue
            }
            for kx in 0..<kw {
              let ix = ox * stride + kx * dilation - pad
              if ix >= 0 && ix < w_in {
                let xv = @tensor.read_f32_at(
                  xi,
                  x_off + (ic * h_in + iy) * w_in + ix,
                ).to_double()
                let wv = @tensor.read_f32_at(
                  wi,
                  w_off + ((oc * c_in_per_g + ic_l) * kh + ky) * kw + kx,
                ).to_double()
                acc = acc + xv * wv
              }
            }
          }
        }
        @tensor.write_f32_at(
          di,
          d_off + (oc * out_h + oy) * out_w + ox,
          Float::from_double(acc),
        )
      }
    }
  }
}

///|
fn run_pool_2d(
  node : @graph.Node,
  kernel : Int32,
  stride : Int32,
  pad : Int32,
  is_max : Bool,
) -> Unit raise @tensor.Refused {
  let x = node.src()[0]
  let dst = node.dst()
  let xi = x.image()
  let di = dst.image()
  let x_off = x.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let w_in = x.dim(0)
  let h_in = x.dim(1)
  let c = x.dim(2)
  let out_w = dst.dim(0)
  let out_h = dst.dim(1)
  for ch in 0..<c {
    for oy in 0..<out_h {
      for ox in 0..<out_w {
        let mut best = -1.0e30F
        let mut sum = 0.0
        let mut count = 0
        for ky in 0..<kernel {
          let iy = oy * stride + ky - pad
          if iy < 0 || iy >= h_in {
            continue
          }
          for kx in 0..<kernel {
            let ix = ox * stride + kx - pad
            if ix >= 0 && ix < w_in {
              let v = @tensor.read_f32_at(
                xi,
                x_off + (ch * h_in + iy) * w_in + ix,
              )
              if v > best {
                best = v
              }
              sum = sum + v.to_double()
              count = count + 1
            }
          }
        }
        let out_v = if is_max {
          if count > 0 {
            best
          } else {
            0.0F
          }
        } else if count > 0 {
          Float::from_double(sum / count.to_double())
        } else {
          0.0F
        }
        @tensor.write_f32_at(di, d_off + (ch * out_h + oy) * out_w + ox, out_v)
      }
    }
  }
}
