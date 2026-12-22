// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The soft maximum of every row: multiplied by `scale`, added to the mask when
/// there is one, shifted by the row's largest value, exponentiated, and divided
/// by the sum.
fn run_soft_max(
  node : @graph.Node,
  scale : Float,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let mask = if src.length() > 1 {
    Some((src[1].image(), src[1].byte_offset() / 4))
  } else {
    None
  }
  let n = dst.dim(0)
  let rows = dst.n_elements() / n
  for r in 0..<rows {
    let at = r * n
    let mut mx = weighted(a, a_off, mask, at, 0, scale)
    for i in 1..<n {
      let v = weighted(a, a_off, mask, at, i, scale)
      if v > mx {
        mx = v
      }
    }
    let mut total = 0.0
    for i in 0..<n {
      total = total +
        @math.expf(weighted(a, a_off, mask, at, i, scale) - mx).to_double()
    }
    let inv = Float::from_double(1.0 / total)
    for i in 0..<n {
      let e = @math.expf(weighted(a, a_off, mask, at, i, scale) - mx)
      @tensor.write_f32_at(d, d_off + at + i, e * inv)
    }
  }
}

///|
/// One value of a row with the scale applied and the mask added.
fn weighted(
  a : FixedArray[Byte],
  a_off : Int32,
  mask : (FixedArray[Byte], Int32)?,
  at : Int32,
  i : Int32,
  scale : Float,
) -> Float {
  let v = @tensor.read_f32_at(a, a_off + at + i) * scale
  match mask {
    Some((m, m_off)) => v + @tensor.read_f32_at(m, m_off + at + i)
    None => v
  }
}

///|
/// Backward adjoint of softmax: `dx_i = p_i * (dy_i - sum_j p_j * dy_j)`.
fn run_softmax_back(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let p = src[0].image()
  let dy = src[1].image()
  let dx = node.dst().image()
  let p_off = src[0].byte_offset() / 4
  let dy_off = src[1].byte_offset() / 4
  let dx_off = node.dst().byte_offset() / 4
  let n = node.dst().dim(0)
  let rows = node.dst().n_elements() / n
  for r in 0..<rows {
    let base = r * n
    let mut dot = 0.0
    for i in 0..<n {
      dot = dot +
        @tensor.read_f32_at(p, p_off + base + i).to_double() *
        @tensor.read_f32_at(dy, dy_off + base + i).to_double()
    }
    for i in 0..<n {
      let pv = @tensor.read_f32_at(p, p_off + base + i).to_double()
      let dyv = @tensor.read_f32_at(dy, dy_off + base + i).to_double()
      @tensor.write_f32_at(
        dx,
        dx_off + base + i,
        Float::from_double(pv * (dyv - dot)),
      )
    }
  }
}
