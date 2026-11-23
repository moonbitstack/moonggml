// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn run_add(node : @graph.Node, vector : Bool) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  add_f32(
    dst.image(),
    0,
    src[0].image(),
    0,
    src[1].image(),
    0,
    dst.n_elements(),
    vector,
  )
}

///|
fn run_mul(node : @graph.Node, vector : Bool) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  mul_f32(
    dst.image(),
    0,
    src[0].image(),
    0,
    src[1].image(),
    0,
    dst.n_elements(),
    vector,
  )
}

///|
fn run_scale(
  node : @graph.Node,
  factor : Float,
  vector : Bool,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  scale_f32(dst.image(), 0, src[0].image(), 0, dst.n_elements(), factor, vector)
}

///|
/// `x / (1 + exp(-x))`.
fn silu(x : Float) -> Float {
  x / (1.0F + @math.expf(-x))
}

///|
/// The tanh form of the Gaussian error linear unit, which is the one models are
/// trained with: `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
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
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, i, silu(@tensor.read_f32_at(a, i)))
  }
}

///|
fn run_gelu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, i, gelu(@tensor.read_f32_at(a, i)))
  }
}

///|
fn run_swiglu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let gate = src[1].image()
  let d = dst.image()
  let n = dst.n_elements()
  for i in 0..<n {
    let x = @tensor.read_f32_at(a, i)
    @tensor.write_f32_at(d, i, silu(x) * @tensor.read_f32_at(gate, i))
  }
}

///|
/// A copy of the bytes, which is what a contiguous value and a plain copy both
/// come down to.
fn run_copy(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let from = src[0].bytes()
  let image = dst.image()
  for i in 0..<image.length() {
    image[i] = from[i]
  }
}
