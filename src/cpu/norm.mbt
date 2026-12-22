// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// `x / sqrt(mean(x * x) + eps)`, one row of the first dimension at a time.
///
/// The sum is taken in double precision, as the reference does: a row of a few
/// thousand activations loses the tail of the sum in single precision.
fn run_rms_norm(
  node : @graph.Node,
  eps : Float,
  vector : Bool,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset()
  let d_off = dst.byte_offset() / 4
  let a_elem_off = a_off / 4
  let n = dst.dim(0)
  let rows = dst.n_elements() / n
  for r in 0..<rows {
    let at = a_off + r * n * 4
    let mean = Float::from_double(sum_sq_f32(a, at, n, vector) / n.to_double())
    let factor = 1.0F / (mean + eps).sqrt()
    for i in 0..<n {
      @tensor.write_f32_at(
        d,
        d_off + r * n + i,
        @tensor.read_f32_at(a, a_elem_off + r * n + i) * factor,
      )
    }
  }
}

///|
/// `(x - mean(x)) / sqrt(variance(x) + eps)`, one row of the first dimension at
/// a time.
fn run_norm(
  node : @graph.Node,
  eps : Float,
  vector : Bool,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset()
  let d_off = dst.byte_offset() / 4
  let a_elem_off = a_off / 4
  let n = dst.dim(0)
  let rows = dst.n_elements() / n
  let centered = FixedArray::make(n, 0.0F)
  for r in 0..<rows {
    let at = a_off + r * n * 4
    let mean = Float::from_double(sum_f32(a, at, n, vector) / n.to_double())
    let mut variance = 0.0
    for i in 0..<n {
      let v = @tensor.read_f32_at(a, a_elem_off + r * n + i) - mean
      centered[i] = v
      variance = variance + v.to_double() * v.to_double()
    }
    variance = variance / n.to_double()
    let factor = 1.0F / Float::from_double(variance + eps.to_double()).sqrt()
    for i in 0..<n {
      @tensor.write_f32_at(d, d_off + r * n + i, centered[i] * factor)
    }
  }
}

///|
/// Group normalization across `groups` channel slices of `a[w, c, n]`.
fn run_group_norm(
  node : @graph.Node,
  groups : Int32,
  eps : Float,
) -> Unit raise @tensor.Refused {
  let src = node.src()[0]
  let dst = node.dst()
  let a = src.image()
  let d = dst.image()
  let a_off = src.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let w = dst.dim(0)
  let c = dst.dim(1)
  let n = dst.n_elements() / (w * c)
  let c_per_g = c / groups
  let group_elems = w * c_per_g
  for batch in 0..<n {
    for g in 0..<groups {
      let base = (batch * groups + g) * group_elems
      let mut sum = 0.0
      for i in 0..<group_elems {
        sum = sum + @tensor.read_f32_at(a, a_off + base + i).to_double()
      }
      let mean = sum / group_elems.to_double()
      let mut var_acc = 0.0
      for i in 0..<group_elems {
        let diff = @tensor.read_f32_at(a, a_off + base + i).to_double() - mean
        var_acc = var_acc + diff * diff
      }
      let inv = 1.0 /
        (var_acc / group_elems.to_double() + eps.to_double()).sqrt()
      for i in 0..<group_elems {
        let v = (@tensor.read_f32_at(a, a_off + base + i).to_double() - mean) *
          inv
        @tensor.write_f32_at(d, d_off + base + i, Float::from_double(v))
      }
    }
  }
}

///|
/// Backward adjoint of `rms_norm`: given `x` and `grad_out`, writes `grad_x`.
fn run_rms_norm_back(
  node : @graph.Node,
  eps : Float,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let x = src[0].image()
  let dy = src[1].image()
  let dx = node.dst().image()
  let x_off = src[0].byte_offset() / 4
  let dy_off = src[1].byte_offset() / 4
  let dx_off = node.dst().byte_offset() / 4
  let n = node.dst().dim(0)
  let rows = node.dst().n_elements() / n
  for r in 0..<rows {
    let base = r * n
    let mut sq = 0.0
    let mut xdy = 0.0
    for i in 0..<n {
      let xv = @tensor.read_f32_at(x, x_off + base + i).to_double()
      let dyv = @tensor.read_f32_at(dy, dy_off + base + i).to_double()
      sq = sq + xv * xv
      xdy = xdy + xv * dyv
    }
    let inv_r = 1.0 / (sq / n.to_double() + eps.to_double()).sqrt()
    let c = inv_r * inv_r * inv_r / n.to_double() * xdy
    for i in 0..<n {
      let xv = @tensor.read_f32_at(x, x_off + base + i).to_double()
      let dyv = @tensor.read_f32_at(dy, dy_off + base + i).to_double()
      @tensor.write_f32_at(
        dx,
        dx_off + base + i,
        Float::from_double(dyv * inv_r - xv * c),
      )
    }
  }
}
