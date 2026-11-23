// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Reorders the dimensions: result dimension `i` reads source dimension
/// `axes[i]`. Both sides are contiguous, so one walk over the result finds every
/// source element.
fn run_permute(
  node : @graph.Node,
  axes : Array[Int32],
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let s_ne = src[0].ne()
  let d_ne = dst.ne()
  let strides = [1, s_ne[0], s_ne[0] * s_ne[1], s_ne[0] * s_ne[1] * s_ne[2]]
  let total = dst.n_elements()
  for index in 0..<total {
    let i0 = index % d_ne[0]
    let rest = index / d_ne[0]
    let i1 = rest % d_ne[1]
    let rest = rest / d_ne[1]
    let i2 = rest % d_ne[2]
    let i3 = rest / d_ne[2]
    let coords = [i0, i1, i2, i3]
    let mut from = 0
    for k in 0..<4 {
      from = from + coords[k] * strides[axes[k]]
    }
    @tensor.write_f32_at(d, index, @tensor.read_f32_at(a, from))
  }
}

///|
/// Swaps the first two dimensions.
fn run_transpose(node : @graph.Node) -> Unit raise @tensor.Refused {
  run_permute(node, [1, 0, 2, 3])
}
