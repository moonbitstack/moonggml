// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// `a[k, m] * b[k, n]` -> `[m, n]`, one row of `a` against one row of `b` at a
/// time.
///
/// Both tensors are contiguous, so a row of `b` is a run of `k` floats and a row
/// of `a` is either a run of `k` floats or `k` values packed in blocks, which
/// are unpacked into a scratch row first. The scratch row is reused for every
/// row, because a quantised weight is read once per column and unpacking it once
/// per row is what makes the loop cheap.
fn run_mul_mat(node : @graph.Node, vector : Bool) -> Unit raise @tensor.Refused {
  let src = node.src()
  let a = src[0]
  if a.dtype() == @tensor.TQ2_0 {
    run_mul_mat_ternary(node, true)
    return
  }
  if a.dtype() == @tensor.TQ1_0 {
    run_mul_mat_ternary(node, false)
    return
  }
  let b = src[1]
  let dst = node.dst()
  let k = a.dim(0)
  let m = a.dim(1)
  let n = b.dim(1)
  let batch = b.n_elements() / (k * n)
  let a_image = a.image()
  let b_image = b.image()
  let d = dst.image()
  let a_off = a.byte_offset()
  let b_off = b.byte_offset()
  let d_off = dst.byte_offset() / 4
  let scratch = FixedArray::make(k * 4, b'\x00')
  let row_bytes = a.dtype().row_bytes(k)
  // A weight row that is not already single precision is unpacked into the
  // scratch row: a block format needs its scale applied, half precision needs
  // widening, and both are cheaper done once per row than once per column.
  let unpack = a.dtype() != @tensor.F32
  for step in 0..<batch {
    let b_base = step * k * n
    let d_base = step * m * n
    for i0 in 0..<m {
      let (row, a_at) = if unpack {
        @quant.dequantize_into_image(
          dtype=a.dtype(),
          image=a_image,
          offset=a_off + i0 * row_bytes,
          dst=scratch,
          n=k,
        )
        (scratch, 0)
      } else {
        (a_image, a_off + i0 * k * 4)
      }
      for i1 in 0..<n {
        let sum = dot_f32(
          row,
          a_at,
          b_image,
          b_off + b_base * 4 + i1 * k * 4,
          k,
          vector,
        )
        @tensor.write_f32_at(d, d_off + d_base + i1 * m + i0, sum)
      }
    }
  }
}
