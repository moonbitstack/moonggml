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
  let mask = if src.length() > 1 { Some(src[1].image()) } else { None }
  let ne = dst.ne()
  let n = ne[0]
  let rows = ne[1] * ne[2] * ne[3]
  for r in 0..<rows {
    let at = r * n
    let mut mx = weighted(a, mask, at, 0, scale)
    for i in 1..<n {
      let v = weighted(a, mask, at, i, scale)
      if v > mx {
        mx = v
      }
    }
    let mut total = 0.0
    for i in 0..<n {
      total = total +
        @math.expf(weighted(a, mask, at, i, scale) - mx).to_double()
    }
    let inv = Float::from_double(1.0 / total)
    for i in 0..<n {
      let e = @math.expf(weighted(a, mask, at, i, scale) - mx)
      @tensor.write_f32_at(d, at + i, e * inv)
    }
  }
}

///|
/// One value of a row with the scale applied and the mask added.
fn weighted(
  a : FixedArray[Byte],
  mask : FixedArray[Byte]?,
  at : Int32,
  i : Int32,
  scale : Float,
) -> Float {
  let v = @tensor.read_f32_at(a, at + i) * scale
  match mask {
    Some(mask) => v + @tensor.read_f32_at(mask, at + i)
    None => v
  }
}
