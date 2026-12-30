// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// BitNet b1.58 ternary matrix multiplication kernel dispatching `@quant`
// multiplication-free LUT / add-sub dot products for `TQ2_0` and `TQ1_0`.

///|
fn run_mul_mat_ternary(
  node : @graph.Node,
  is_tq2 : Bool,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let a = src[0]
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
  let b_off = b.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let row_bytes = a.dtype().row_bytes(k)
  let act = Array::make(k, 0.0F)
  for step in 0..<batch {
    let b_base = step * k * n
    let d_base = step * m * n
    for i1 in 0..<n {
      let col_off = b_off + b_base + i1 * k
      for j in 0..<k {
        act[j] = @tensor.read_f32_at(b_image, col_off + j)
      }
      if is_tq2 {
        let lut = @quant.build_ternary_lut(act[:])
        for i0 in 0..<m {
          let sum = @quant.vec_dot_tq2_0_lut(
            a_image,
            a_off + i0 * row_bytes,
            lut[:],
            k,
          )
          @tensor.write_f32_at(d, d_off + d_base + i1 * m + i0, sum)
        }
      } else {
        for i0 in 0..<m {
          let sum = @quant.vec_dot_tq1_0_act(
            a_image,
            a_off + i0 * row_bytes,
            act[:],
            k,
          )
          @tensor.write_f32_at(d, d_off + d_base + i1 * m + i0, sum)
        }
      }
    }
  }
}
