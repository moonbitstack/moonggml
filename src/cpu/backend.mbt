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
    SetRows => run_set_rows(node)
    MulMatId => run_mul_mat_id(node, vector)
    Clamp(lo, hi) => run_clamp(node, lo, hi)
    Where => run_where(node)
    GroupNorm(groups, eps) => run_group_norm(node, groups, eps)
    Rope2d(cfg) => run_rope_2d(node, cfg)
    FlashAttn(scale, window) => run_flash_attn(node, scale, window)
    SsmConv => run_ssm_conv(node)
    SsmScan => run_ssm_scan(node)
    Im2Col(kh, kw, stride, pad) => run_im2col(node, kh, kw, stride, pad)
    Conv1d(stride, pad, groups) => run_conv_1d(node, stride, pad, groups)
    Conv2d(stride, pad, dilation, groups) =>
      run_conv_2d(node, stride, pad, dilation, groups)
    Pool2d(kernel, stride, pad, is_max) =>
      run_pool_2d(node, kernel, stride, pad, is_max)
    RmsNormBack(eps) => run_rms_norm_back(node, eps)
    SiluBack => run_silu_back(node)
    SoftmaxBack => run_softmax_back(node)
    CrossEntropyLoss => run_cross_entropy_loss(node)
  }
}
