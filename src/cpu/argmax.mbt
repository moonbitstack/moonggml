// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The position of the largest number in each row, as I32.
///
/// A tie goes to the last of the equal values, which is what the reference does
/// and what a model's argmax over logits comes down to in practice.
fn run_argmax(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let a = src[0].image()
  let dst = node.dst()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = src[0].dim(0)
  let rows = src[0].dim(1)
  for r in 0..<rows {
    let mut best = @tensor.read_f32_at(a, a_off + r * n)
    let mut arg = 0
    for i in 1..<n {
      let v = @tensor.read_f32_at(a, a_off + r * n + i)
      if v > best {
        best = v
        arg = i
      } else if v == best {
        arg = i
      }
    }
    @tensor.write_i32_at(d, d_off + r, arg)
  }
}
