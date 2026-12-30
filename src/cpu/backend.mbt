// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Three-layer `@moonknob`-arbitrated configuration for the CPU backend.
#derive(Eq)
pub(all) struct CpuConfig {
  threads : Int32
  vector : Bool
  tile_m : Int32
  tile_n : Int32
  online_q8_act : Bool
}

///|
/// Default CPU execution configuration.
pub let default_cpu_config : CpuConfig = {
  threads: 1,
  vector: true,
  tile_m: 16,
  tile_n: 16,
  online_q8_act: true,
}

///|
/// Resolves `CpuConfig` using `@moonknob.Merge` (`Preset < Config < Flat`).
#callsite(autofill(loc))
pub fn CpuConfig::resolve(
  config? : CpuConfig,
  threads? : Int32,
  vector? : Bool,
  tile_m? : Int32,
  tile_n? : Int32,
  online_q8_act? : Bool,
  wins~ : @moonknob.Wins = @moonknob.Extra,
  loc~ : SourceLoc,
) -> CpuConfig {
  ignore(loc)
  let m = @moonknob.Merge::new(wins)
  let base = match config {
    Some(c) => c
    None => default_cpu_config
  }
  {
    threads: m.pick("threads", base.threads, threads),
    vector: m.pick("vector", base.vector, vector),
    tile_m: m.pick("tile_m", base.tile_m, tile_m),
    tile_n: m.pick("tile_n", base.tile_n, tile_n),
    online_q8_act: m.pick("online_q8_act", base.online_q8_act, online_q8_act),
  }
}

///|
/// The backend that needs nothing: plain MoonBit over memory the host owns.
pub struct Cpu {
  vector : Bool
  config : CpuConfig
}

///|
/// The usual setting: vectors on.
pub let cpu : Cpu = { vector: true, config: default_cpu_config, }

///|
pub fn Cpu::new(vector~ : Bool = true) -> Cpu {
  { vector, config: { ..default_cpu_config, vector, }, }
}

///|
/// Constructs a `Cpu` backend from a resolved `CpuConfig`.
pub fn Cpu::from_config(config : CpuConfig) -> Cpu {
  { vector: config.vector, config, }
}

///|
pub fn Cpu::vector(self : Cpu) -> Bool {
  self.vector
}

///|
pub fn Cpu::config(self : Cpu) -> CpuConfig {
  self.config
}

///|
pub impl @backend.Backend for Cpu with fn name(_self) {
  "cpu"
}

///|
pub impl @backend.Backend for Cpu with fn supports_op(_self, _op) {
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
    FlashAttnPaged(scale, block_size, window) =>
      run_flash_attn_paged_node(node, scale, block_size, window)
    MlaAttn(scale, d_c, d_r) => run_mla_attn(node, scale, d_c, d_r)
    SsmConv => run_ssm_conv(node)
    SsmScan => run_ssm_scan(node)
    Im2Col(kh, kw, stride, pad) => run_im2col(node, kh, kw, stride, pad)
    Conv1d(stride, pad, groups) => run_conv_1d(node, stride, pad, groups)
    Conv2d(stride, pad, dilation, groups) =>
      run_conv_2d(node, stride, pad, dilation, groups)
    Pool2d(kernel, stride, pad, is_max) =>
      run_pool_2d(node, kernel, stride, pad, is_max)
    RmsNormBack(eps) => run_rms_norm_back(node, eps)
    LayerNormBack(eps) => run_layer_norm_back(node, eps)
    SiluBack => run_silu_back(node)
    GeluBack => run_gelu_back(node)
    RopeBack(cfg) => run_rope_back(node, cfg)
    SoftmaxBack => run_softmax_back(node)
    FlashAttnBack(scale) => run_flash_attn_back(node, scale)
    CrossEntropyLoss => run_cross_entropy_loss(node)
  }
}

///|
fn run_flash_attn_paged_node(
  node : @graph.Node,
  scale : Float,
  block_size : Int32,
  window : Int32,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let q = src[0].to_f32()
  let k_flat = src[1].to_f32()
  let v_flat = src[2].to_f32()
  let block_table = src[3].to_i32()
  let head_dim = src[0].dim(0)
  let block_elems = block_size * head_dim
  let n_blocks = k_flat.length() / block_elems
  let k_blocks = Array::makei(n_blocks, fn(b) {
    k_flat[b * block_elems:(b + 1) * block_elems].to_owned()
  })
  let v_blocks = Array::makei(n_blocks, fn(b) {
    v_flat[b * block_elems:(b + 1) * block_elems].to_owned()
  })
  let n_tokens = block_table.length() * block_size
  let out = flash_attn_paged(
    q~,
    k_blocks~,
    v_blocks~,
    block_table~,
    block_size~,
    n_tokens~,
    head_dim~,
    scale~,
    window~,
  )
  let d = node.dst().image()
  let d_off = node.dst().byte_offset() / 4
  for i, v in out {
    @tensor.write_f32_at(d, d_off + i, v)
  }
}

///|
fn run_rope_back(
  node : @graph.Node,
  cfg : @graph.Rope,
) -> Unit raise @tensor.Refused {
  // Inverse rotary embedding negates the rotation angle via negative freq_scale
  // (or equivalently applies -sin); reuse forward with negated angles by swapping pairs.
  let inv_cfg = { ..cfg, freq_scale: -cfg.freq_scale, }
  run_rope(node, inv_cfg)
}

///|
fn run_flash_attn_back(
  node : @graph.Node,
  scale : Float,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let q = src[0].to_f32()
  let k = src[1].to_f32()
  let v = src[2].to_f32()
  let out = src[3].to_f32()
  let dy = src[4].to_f32()
  let head_dim = src[0].dim(0)
  let n_q = src[0].dim(1)
  let n_kv = src[1].dim(1)
  let d_img = node.dst().image()
  let d_off = node.dst().byte_offset() / 4
  for iq in 0..<n_q {
    let q_base = iq * head_dim
    let mut d_dot_o = 0.0
    for d in 0..<head_dim {
      d_dot_o = d_dot_o +
        dy[q_base + d].to_double() * out[q_base + d].to_double()
    }
    let scores = Array::make(n_kv, 0.0)
    let mut mx = -1.0e30
    for ik in 0..<n_kv {
      let k_base = ik * head_dim
      let mut s = 0.0
      for d in 0..<head_dim {
        s = s + q[q_base + d].to_double() * k[k_base + d].to_double()
      }
      scores[ik] = s * scale.to_double()
      if scores[ik] > mx {
        mx = scores[ik]
      }
    }
    let mut sum_e = 0.0
    for ik in 0..<n_kv {
      scores[ik] = @math.exp(scores[ik] - mx)
      sum_e = sum_e + scores[ik]
    }
    let dq = Array::make(head_dim, 0.0)
    for ik in 0..<n_kv {
      let p = scores[ik] / sum_e
      let k_base = ik * head_dim
      let v_base = ik * head_dim
      let mut dp = 0.0
      for d in 0..<head_dim {
        dp = dp + dy[q_base + d].to_double() * v[v_base + d].to_double()
      }
      let ds = p * (dp - d_dot_o) * scale.to_double()
      for d in 0..<head_dim {
        dq[d] = dq[d] + ds * k[k_base + d].to_double()
      }
    }
    for d in 0..<head_dim {
      @tensor.write_f32_at(d_img, d_off + q_base + d, Float::from_double(dq[d]))
    }
  }
}
