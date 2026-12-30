// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// `a[k, m] * b[k, n, ...]` -> `[m, n, ...]`, with `a` allowed to be quantised.
pub fn Ctx::mul_mat(
  self : Ctx,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  if !a.dtype().is_float() {
    raise @tensor.Refused(
      "mul_mat needs a float weight; \{a.dtype()} is not one",
    )
  }
  need_f32(b, "mul_mat")
  if a.dim(0) != b.dim(0) {
    raise @tensor.Refused(
      "mul_mat needs the same inner length; \{a.shape_text()} and \{b.shape_text()} differ",
    )
  }
  let b_rank = b.ndim()
  let out_rank = if b_rank < 2 { 2 } else { b_rank }
  let out_ne = Array::make(out_rank, 1)
  out_ne[0] = a.dim(1)
  out_ne[1] = b.dim(1)
  for i in 2..<out_rank {
    out_ne[i] = b.dim(i)
  }
  self.apply(op=MulMat, src=[a, b], ne=out_ne)
}

///|
/// `rows` of `a`, chosen by the integers in `ids`.
pub fn Ctx::get_rows(
  self : Ctx,
  a : @tensor.Tensor,
  ids : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  if !a.dtype().is_float() {
    raise @tensor.Refused(
      "get_rows needs a float table; \{a.dtype()} is not one",
    )
  }
  if ids.dtype() != @tensor.I32 {
    raise @tensor.Refused(
      "get_rows reads row numbers from I32; \{ids.dtype()} given",
    )
  }
  let count = ids.n_elements()
  self.apply(op=GetRows, src=[a, ids], ne=[a.dim(0), count])
}

///|
/// Writes `rows` into `table` at the indices named in `ids` (I32).
pub fn Ctx::set_rows(
  self : Ctx,
  table : @tensor.Tensor,
  rows : @tensor.Tensor,
  ids : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(table, "set_rows")
  need_f32(rows, "set_rows")
  if ids.dtype() != @tensor.I32 {
    raise @tensor.Refused("set_rows reads I32 row ids")
  }
  if table.dim(0) != rows.dim(0) {
    raise @tensor.Refused("set_rows row width mismatch")
  }
  self.apply(op=SetRows, src=[table, rows, ids], ne=table.ne())
}

///|
/// Sparse routed MoE matrix multiply: `experts[k, m, n_exp] * x[k, n_slot, n_tok]`
/// routed by integer expert IDs `ids[n_slot, n_tok]` -> `[m, n_slot, n_tok]`.
pub fn Ctx::mul_mat_id(
  self : Ctx,
  experts : @tensor.Tensor,
  x : @tensor.Tensor,
  ids : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  if !experts.dtype().is_float() {
    raise @tensor.Refused("mul_mat_id needs float expert weights")
  }
  need_f32(x, "mul_mat_id")
  if ids.dtype() != @tensor.I32 {
    raise @tensor.Refused("mul_mat_id reads I32 expert ids")
  }
  if experts.dim(0) != x.dim(0) {
    raise @tensor.Refused("mul_mat_id inner dimension mismatch")
  }
  self.apply(op=MulMatId, src=[experts, x, ids], ne=[
    experts.dim(1),
    ids.dim(0),
    ids.dim(1),
  ])
}

///|
/// Attaches a fused `@moontile` kernel node directly to the graph.
pub fn Ctx::fused_tile(
  self : Ctx,
  spec~ : @kernel.KernelSpec,
  src~ : Array[@tensor.Tensor],
  ne~ : Array[Int32],
) -> @tensor.Tensor raise @tensor.Refused {
  self.apply(op=FusedTile(spec), src~, ne~)
}

///|
/// Collective reduction across a device mesh axis.
pub fn Ctx::all_reduce(
  self : Ctx,
  a : @tensor.Tensor,
  op~ : @mpi.ReduceOp = @mpi.Sum,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "all_reduce")
  self.apply(op=AllReduce(op), src=[a], ne=a.ne())
}

///|
/// `a / sqrt(mean(a * a) + eps)`, over the first dimension of every row.
pub fn Ctx::rms_norm(
  self : Ctx,
  a : @tensor.Tensor,
  eps~ : Float = 1.0e-5F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "rms_norm")
  self.apply(op=RmsNorm(eps), src=[a], ne=a.ne())
}

///|
/// `(a - mean(a)) / sqrt(variance(a) + eps)`, over the first dimension of every row.
pub fn Ctx::norm(
  self : Ctx,
  a : @tensor.Tensor,
  eps~ : Float = 1.0e-5F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "norm")
  self.apply(op=Norm(eps), src=[a], ne=a.ne())
}

///|
/// Group normalization across `groups` channel slices with stability `eps`.
pub fn Ctx::group_norm(
  self : Ctx,
  a : @tensor.Tensor,
  groups~ : Int32,
  eps~ : Float = 1.0e-5F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "group_norm")
  if groups < 1 || a.dim(1) % groups != 0 {
    raise @tensor.Refused(
      "group_norm groups \{groups} must divide dim(1)=\{a.dim(1)}",
    )
  }
  self.apply(op=GroupNorm(groups, eps), src=[a], ne=a.ne())
}

///|
/// Turns `a` at the positions in `pos` (I32).
pub fn Ctx::rope(
  self : Ctx,
  a : @tensor.Tensor,
  pos : @tensor.Tensor,
  rope~ : Rope = rope,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "rope")
  if pos.dtype() != @tensor.I32 {
    raise @tensor.Refused("rope reads positions from I32; \{pos.dtype()} given")
  }
  let d0 = a.dim(0)
  let d2 = a.dim(2)
  if d0 % 2 != 0 {
    raise @tensor.Refused(
      "rope turns pairs of features; \{a.shape_text()} has an odd first dimension",
    )
  }
  let n_dims = if rope.n_dims == 0 { d0 } else { rope.n_dims }
  if n_dims % 2 != 0 || n_dims > d0 {
    raise @tensor.Refused(
      "rope turns \{n_dims} features of \{a.shape_text()}; it needs an even number, at most the first dimension",
    )
  }
  if pos.n_elements() != d2 {
    raise @tensor.Refused(
      "rope has \{pos.n_elements()} positions for \{d2} tokens",
    )
  }
  let cfg = {
    n_dims,
    mode: rope.mode,
    freq_base: rope.freq_base,
    freq_scale: rope.freq_scale,
    ext_factor: rope.ext_factor,
    attn_factor: rope.attn_factor,
    beta_fast: rope.beta_fast,
    beta_slow: rope.beta_slow,
    n_ctx_orig: rope.n_ctx_orig,
  }
  self.apply(op=Rope(cfg), src=[a, pos], ne=a.ne())
}

///|
/// 2D rotary position embedding for vision tokens.
pub fn Ctx::rope_2d(
  self : Ctx,
  a : @tensor.Tensor,
  positions : @tensor.Tensor,
  cfg~ : Rope = rope,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "rope_2d")
  if positions.dtype() != @tensor.I32 {
    raise @tensor.Refused("rope_2d reads I32 positions")
  }
  self.apply(op=Rope2d(cfg), src=[a, positions], ne=a.ne())
}

///|
/// A soft maximum over the first dimension of every row.
pub fn Ctx::soft_max(
  self : Ctx,
  a : @tensor.Tensor,
  mask? : @tensor.Tensor,
  scale~ : Float = 1.0F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "soft_max")
  match mask {
    Some(mask) => {
      need_same_shape(a, mask, "soft_max")
      need_f32(mask, "soft_max")
      self.apply(op=SoftMax(scale), src=[a, mask], ne=a.ne())
    }
    None => self.apply(op=SoftMax(scale), src=[a], ne=a.ne())
  }
}

///|
/// `a / (1 + exp(-a))`.
pub fn Ctx::silu(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "silu")
  self.apply(op=Silu, src=[a], ne=a.ne())
}

///|
/// The tanh form of the Gaussian error linear unit.
pub fn Ctx::gelu(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "gelu")
  self.apply(op=Gelu, src=[a], ne=a.ne())
}

///|
/// `silu(a) * gate`.
pub fn Ctx::swiglu(
  self : Ctx,
  a : @tensor.Tensor,
  gate : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "swiglu")
  need_same_shape(a, gate, "swiglu")
  need_f32(gate, "swiglu")
  self.apply(op=SwiGlu, src=[a, gate], ne=a.ne())
}

///|
/// The position of the largest number in each row of `a`, as I32.
pub fn Ctx::argmax(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "argmax")
  if a.dim(2) != 1 || a.dim(3) != 1 || a.ndim() > 4 {
    raise @tensor.Refused("argmax reads a matrix; \{a.shape_text()} is not one")
  }
  self.apply(op=ArgMax, src=[a], ne=[a.dim(1)])
}

///|
/// Online scaled dot-product attention with optional mask and sliding window.
pub fn Ctx::flash_attn(
  self : Ctx,
  q : @tensor.Tensor,
  k : @tensor.Tensor,
  v : @tensor.Tensor,
  scale~ : Float,
  window~ : Int32 = 0,
  mask? : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(q, "flash_attn")
  need_f32(k, "flash_attn")
  need_f32(v, "flash_attn")
  if q.dim(0) != k.dim(0) || k.dim(0) != v.dim(0) {
    raise @tensor.Refused("flash_attn head dim mismatch")
  }
  let srcs = match mask {
    Some(m) => [q, k, v, m]
    None => [q, k, v]
  }
  self.apply(op=FlashAttn(scale, window), src=srcs, ne=q.ne())
}

///|
/// First-class paged FlashAttention node reading KV blocks via `block_table` (I32).
pub fn Ctx::flash_attn_paged(
  self : Ctx,
  q : @tensor.Tensor,
  k_blocks : @tensor.Tensor,
  v_blocks : @tensor.Tensor,
  block_table : @tensor.Tensor,
  scale~ : Float,
  block_size~ : Int32,
  window~ : Int32 = 0,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(q, "flash_attn_paged")
  if block_table.dtype() != @tensor.I32 {
    raise @tensor.Refused("flash_attn_paged reads I32 block_table")
  }
  if block_size < 1 {
    raise @tensor.Refused("flash_attn_paged block_size must be >= 1")
  }
  self.apply(
    op=FlashAttnPaged(scale, block_size, window),
    src=[q, k_blocks, v_blocks, block_table],
    ne=q.ne(),
  )
}

///|
/// Multi-Head Latent Attention (MLA) absorbed-projection kernel node:
/// `q_nope[d_c, n_h]`, `q_rope[d_r, n_h]`, `c_kv[d_c, n_tok]`, `k_rope[d_r, n_tok]`.
pub fn Ctx::mla_attn(
  self : Ctx,
  q_nope : @tensor.Tensor,
  q_rope : @tensor.Tensor,
  c_kv : @tensor.Tensor,
  k_rope : @tensor.Tensor,
  scale~ : Float,
  d_c~ : Int32,
  d_r~ : Int32,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(q_nope, "mla_attn")
  need_f32(q_rope, "mla_attn")
  need_f32(c_kv, "mla_attn")
  need_f32(k_rope, "mla_attn")
  if d_c < 1 || d_r < 0 {
    raise @tensor.Refused("mla_attn requires d_c >= 1 and d_r >= 0")
  }
  if q_nope.dim(0) != d_c || c_kv.dim(0) != d_c {
    raise @tensor.Refused("mla_attn latent dim mismatch")
  }
  if d_r > 0 && (q_rope.dim(0) != d_r || k_rope.dim(0) != d_r) {
    raise @tensor.Refused("mla_attn decoupled rope dim mismatch")
  }
  self.apply(
    op=MlaAttn(scale, d_c, d_r),
    src=[q_nope, q_rope, c_kv, k_rope],
    ne=q_nope.ne(),
  )
}
