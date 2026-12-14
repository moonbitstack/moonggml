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
