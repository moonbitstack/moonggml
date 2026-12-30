// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn run_scale(
  node : @graph.Node,
  factor : Float,
  vector : Bool,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  scale_f32(
    dst.image(),
    dst.byte_offset(),
    src[0].image(),
    src[0].byte_offset(),
    dst.n_elements(),
    factor,
    vector,
  )
}

///|
fn run_relu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    let v = @tensor.read_f32_at(a, a_off + i)
    @tensor.write_f32_at(d, d_off + i, if v > 0.0F { v } else { 0.0F })
  }
}

///|
fn run_exp(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(
      d,
      d_off + i,
      @math.expf(@tensor.read_f32_at(a, a_off + i)),
    )
  }
}

///|
fn run_log(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(
      d,
      d_off + i,
      @math.lnf(@tensor.read_f32_at(a, a_off + i)),
    )
  }
}

///|
fn run_tanh(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(
      d,
      d_off + i,
      @math.tanhf(@tensor.read_f32_at(a, a_off + i)),
    )
  }
}

///|
fn run_neg(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, d_off + i, -@tensor.read_f32_at(a, a_off + i))
  }
}

///|
fn run_sqrt(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, d_off + i, @tensor.read_f32_at(a, a_off + i).sqrt())
  }
}

///|
/// `x / (1 + exp(-x))`.
fn silu(x : Float) -> Float {
  x / (1.0F + @math.expf(-x))
}

///|
/// Tanh approximation of GELU.
fn gelu(x : Float) -> Float {
  let inner = 0.7978845608028654F * x * (1.0F + 0.044715F * x * x)
  0.5F * x * (1.0F + @math.tanhf(inner))
}

///|
fn run_silu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, d_off + i, silu(@tensor.read_f32_at(a, a_off + i)))
  }
}

///|
fn run_gelu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, d_off + i, gelu(@tensor.read_f32_at(a, a_off + i)))
  }
}

///|
/// A copy of the bytes, honouring `byte_offset` on source and destination.
fn run_copy(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let from = src[0].bytes()
  let image = dst.image()
  let d_off = dst.byte_offset()
  for i in 0..<from.length() {
    image[d_off + i] = from[i]
  }
}

///|
fn run_clamp(
  node : @graph.Node,
  lo : Float,
  hi : Float,
) -> Unit raise @tensor.Refused {
  let a = node.src()[0].image()
  let d = node.dst().image()
  let a_off = node.src()[0].byte_offset() / 4
  let d_off = node.dst().byte_offset() / 4
  let n = node.dst().n_elements()
  for i in 0..<n {
    let v = @tensor.read_f32_at(a, a_off + i)
    let c = if v < lo { lo } else if v > hi { hi } else { v }
    @tensor.write_f32_at(d, d_off + i, c)
  }
}

///|
fn run_silu_back(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let x = src[0].image()
  let dy = src[1].image()
  let dx = node.dst().image()
  let x_off = src[0].byte_offset() / 4
  let dy_off = src[1].byte_offset() / 4
  let dx_off = node.dst().byte_offset() / 4
  let n = node.dst().n_elements()
  for i in 0..<n {
    let xv = @tensor.read_f32_at(x, x_off + i).to_double()
    let sig = 1.0 / (1.0 + @math.exp(-xv))
    let grad = sig * (1.0 + xv * (1.0 - sig))
    let dyv = @tensor.read_f32_at(dy, dy_off + i).to_double()
    @tensor.write_f32_at(dx, dx_off + i, Float::from_double(dyv * grad))
  }
}

///|
fn run_gelu_back(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let x = src[0].image()
  let dy = src[1].image()
  let dx = node.dst().image()
  let x_off = src[0].byte_offset() / 4
  let dy_off = src[1].byte_offset() / 4
  let dx_off = node.dst().byte_offset() / 4
  let n = node.dst().n_elements()
  let k = 0.7978845608028654
  let c = 0.044715
  for i in 0..<n {
    let xv = @tensor.read_f32_at(x, x_off + i).to_double()
    let u = k * (xv + c * xv * xv * xv)
    let th = @math.tanh(u)
    let du = k * (1.0 + 3.0 * c * xv * xv)
    let grad = 0.5 * (1.0 + th) + 0.5 * xv * (1.0 - th * th) * du
    let dyv = @tensor.read_f32_at(dy, dy_off + i).to_double()
    @tensor.write_f32_at(dx, dx_off + i, Float::from_double(dyv * grad))
  }
}

///|
fn run_layer_norm_back(
  node : @graph.Node,
  eps : Float,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let x_img = src[0].image()
  let dy_img = src[1].image()
  let dx_img = node.dst().image()
  let x_off = src[0].byte_offset() / 4
  let dy_off = src[1].byte_offset() / 4
  let dx_off = node.dst().byte_offset() / 4
  let cols = src[0].dim(0)
  let rows = src[0].n_elements() / cols
  let n_f = cols.to_double()
  for r in 0..<rows {
    let base = r * cols
    let mut mean = 0.0
    for c in 0..<cols {
      mean = mean + @tensor.read_f32_at(x_img, x_off + base + c).to_double()
    }
    mean = mean / n_f
    let mut variance = 0.0
    for c in 0..<cols {
      let diff = @tensor.read_f32_at(x_img, x_off + base + c).to_double() - mean
      variance = variance + diff * diff
    }
    variance = variance / n_f
    let inv_std = 1.0 / (variance + eps.to_double()).sqrt()
    let mut sum_dy = 0.0
    let mut sum_dy_xhat = 0.0
    for c in 0..<cols {
      let xhat = (
          @tensor.read_f32_at(x_img, x_off + base + c).to_double() - mean
        ) *
        inv_std
      let dy = @tensor.read_f32_at(dy_img, dy_off + base + c).to_double()
      sum_dy = sum_dy + dy
      sum_dy_xhat = sum_dy_xhat + dy * xhat
    }
    for c in 0..<cols {
      let xhat = (
          @tensor.read_f32_at(x_img, x_off + base + c).to_double() - mean
        ) *
        inv_std
      let dy = @tensor.read_f32_at(dy_img, dy_off + base + c).to_double()
      let dx = inv_std / n_f * (n_f * dy - sum_dy - xhat * sum_dy_xhat)
      @tensor.write_f32_at(dx_img, dx_off + base + c, Float::from_double(dx))
    }
  }
}
