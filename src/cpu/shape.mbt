// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Reorders the dimensions for arbitrary rank `N`: result dimension `i` reads
/// source dimension `axes[i]`, honouring `byte_offset`.
fn run_permute(
  node : @graph.Node,
  axes : Array[Int32],
) -> Unit raise @tensor.Refused {
  let src = node.src()[0]
  let dst = node.dst()
  let a = src.image()
  let d = dst.image()
  let a_off = src.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let rank = axes.length()
  let s_strides = Array::make(rank, 1)
  for k in 1..<rank {
    s_strides[k] = s_strides[k - 1] * src.dim(k - 1)
  }
  let d_ne = Array::makei(rank, fn(k) { dst.dim(k) })
  let total = dst.n_elements()
  let coords = Array::make(rank, 0)
  for index in 0..<total {
    let mut rem = index
    for k in 0..<rank {
      coords[k] = rem % d_ne[k]
      rem = rem / d_ne[k]
    }
    let mut from = 0
    for k in 0..<rank {
      from = from + coords[k] * s_strides[axes[k]]
    }
    @tensor.write_f32_at(d, d_off + index, @tensor.read_f32_at(a, a_off + from))
  }
}

///|
/// Swaps the first two dimensions.
fn run_transpose(node : @graph.Node) -> Unit raise @tensor.Refused {
  let dst = node.dst()
  let rank = dst.ndim()
  let axes = Array::makei(rank, fn(i) { i })
  if rank >= 2 {
    axes[0] = 1
    axes[1] = 0
  }
  run_permute(node, axes)
}
