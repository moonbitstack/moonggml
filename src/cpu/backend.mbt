// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The backend that needs nothing: plain MoonBit over memory the host owns.
///
/// `vector` chooses between the 128-bit form of the arithmetic and the element
/// by element form. Both are always compiled; the choice is what the caller
/// wants to measure, and the tests run both against the same reference.
pub struct Cpu {
  vector : Bool
}

///|
/// The usual setting: vectors on.
pub let cpu : Cpu = { vector: true, }

///|
pub fn Cpu::new(vector~ : Bool = true) -> Cpu {
  { vector, }
}

///|
pub fn Cpu::vector(self : Cpu) -> Bool {
  self.vector
}

///|
pub impl @backend.Backend for Cpu with fn name(_self) {
  "cpu"
}

///|
pub impl @backend.Backend for Cpu with fn supports_op(_self, _op) {
  // The single backend of this segment takes every operation the graph has.
  true
}

///|
pub impl @backend.Backend for Cpu with fn alloc(_self, tensor) {
  tensor.set_storage(@tensor.HostStorage::new(byte_len=tensor.byte_len()))
}

///|
pub impl @backend.Backend for Cpu with fn upload(_self, tensor, bytes) {
  let image = tensor.image()
  if bytes.length() != image.length() {
    raise @tensor.Refused(
      "\{tensor.name()} takes \{image.length()} bytes, \{bytes.length()} uploaded",
    )
  }
  for i in 0..<image.length() {
    image[i] = bytes[i]
  }
}

///|
pub impl @backend.Backend for Cpu with fn read_back(_self, tensor) {
  Bytes::from_array(tensor.image())
}

///|
pub impl @backend.Backend for Cpu with fn compute(self, graph, slice) {
  let nodes = graph.nodes()
  for i in slice.first()..<slice.last() {
    run_node(nodes[i], self.vector)
  }
}

///|
fn run_node(node : @graph.Node, vector : Bool) -> Unit raise @tensor.Refused {
  match node.op() {
    GetRows => run_get_rows(node)
    MulMat => run_mul_mat(node, vector)
    Add => run_add(node, vector)
    Sub => run_sub(node)
    Mul => run_mul(node, vector)
    Div => run_div(node)
    Scale(factor) => run_scale(node, factor, vector)
    Relu => run_relu(node)
    Exp => run_exp(node)
    Log => run_log(node)
    Tanh => run_tanh(node)
    Neg => run_neg(node)
    Sqrt => run_sqrt(node)
    Sum(axis) => run_sum(node, axis)
    RmsNorm(eps) => run_rms_norm(node, eps, vector)
    Norm(eps) => run_norm(node, eps, vector)
    Rope(cfg) => run_rope(node, cfg)
    SoftMax(scale) => run_soft_max(node, scale)
    Silu => run_silu(node)
    Gelu => run_gelu(node)
    SwiGlu => run_swiglu(node)
    Cpy => run_copy(node)
    Cont => run_copy(node)
    Permute(axes) => run_permute(node, axes)
    Transpose => run_transpose(node)
    View(_) => run_copy(node)
    Reshape(_) => run_copy(node)
    ArgMax => run_argmax(node)
    FusedTile(spec) => run_fused_tile(node, spec)
    AllReduce(_) => run_copy(node)
  }
}
