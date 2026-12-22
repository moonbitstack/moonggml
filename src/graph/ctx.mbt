// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Builds a graph.
///
/// Every method here reads values and returns a new one; nothing is written in
/// place. Shapes and types are checked as the graph is built, so a mistake is
/// reported where it is made rather than when the graph runs.
pub struct Ctx {
  graph : Graph
}

///|
pub fn Ctx::new() -> Ctx {
  { graph: Graph::new(), }
}

///|
/// The graph built so far.
pub fn Ctx::graph(self : Ctx) -> Graph {
  self.graph
}

///|
/// Reads `tensor` from outside the graph: its numbers are already there, and no
/// step produces it.
pub fn Ctx::input(
  self : Ctx,
  tensor : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  if tensor.storage() is None {
    raise @tensor.Refused(
      "input \"\{tensor.name()}\" has no numbers; build it with Tensor::from_f32 or Ctx::zeros",
    )
  }
  for known in self.graph.inputs {
    if physical_equal(known, tensor) {
      // The same value offered twice is one input, not two copies of it.
      return known
    }
  }
  self.graph.inputs.push(tensor)
  tensor
}

///|
/// An input whose numbers are all zero, for a caller that fills them at run time,
/// such as a cache that grows one token at a time.
pub fn Ctx::zeros(
  self : Ctx,
  dtype~ : @tensor.Dtype,
  ne~ : Array[Int32],
  name~ : String = "",
) -> @tensor.Tensor raise @tensor.Refused {
  let tensor = @tensor.Tensor::new(dtype~, ne~, name~)
  tensor.set_storage(@tensor.HostStorage::new(byte_len=tensor.byte_len()))
  self.input(tensor)
}

///|
/// Marks `tensor` as donated for in-place buffer aliasing and registers it as
/// an input.
pub fn Ctx::donate(
  self : Ctx,
  tensor : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  self.input(tensor.donate())
}

///|
/// Asks the graph to keep a value, so it survives the run and can be read back.
pub fn Ctx::output(self : Ctx, tensor : @tensor.Tensor) -> @tensor.Tensor {
  self.graph.outputs.push(tensor)
  tensor
}

///|
fn Ctx::apply(
  self : Ctx,
  op~ : Op,
  src~ : Array[@tensor.Tensor],
  ne~ : Array[Int32],
) -> @tensor.Tensor raise @tensor.Refused {
  let dtypes = []
  for t in src {
    dtypes.push(t.dtype())
  }
  let dst = @tensor.Tensor::new(dtype=op.out_dtype(dtypes), ne~)
  self.graph.nodes.push(Node::new(op~, src~, dst~))
  dst
}

///|
fn need_f32(tensor : @tensor.Tensor, op : String) -> Unit raise @tensor.Refused {
  if tensor.dtype() != @tensor.F32 {
    raise @tensor.Refused(
      "\{op} reads \{tensor.dtype()}; convert the value to F32 first",
    )
  }
}

///|
fn need_same_shape(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  op : String,
) -> Unit raise @tensor.Refused {
  let ra = a.ndim()
  let rb = b.ndim()
  let max_r = if ra > rb { ra } else { rb }
  for i in 0..<max_r {
    if a.dim(i) != b.dim(i) {
      raise @tensor.Refused(
        "\{op} needs one shape; \{a.shape_text()} and \{b.shape_text()} differ in dimension \{i}",
      )
    }
  }
}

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
/// Element by element sum.
pub fn Ctx::add(
  self : Ctx,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "add")
  need_same_shape(a, b, "add")
  need_f32(b, "add")
  self.apply(op=Add, src=[a, b], ne=a.ne())
}

///|
/// Element by element difference `a - b`.
pub fn Ctx::sub(
  self : Ctx,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "sub")
  need_same_shape(a, b, "sub")
  need_f32(b, "sub")
  self.apply(op=Sub, src=[a, b], ne=a.ne())
}

///|
/// Element by element product.
pub fn Ctx::mul(
  self : Ctx,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "mul")
  need_same_shape(a, b, "mul")
  need_f32(b, "mul")
  self.apply(op=Mul, src=[a, b], ne=a.ne())
}

///|
/// Element by element quotient `a / b`.
pub fn Ctx::div(
  self : Ctx,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "div")
  need_same_shape(a, b, "div")
  need_f32(b, "div")
  self.apply(op=Div, src=[a, b], ne=a.ne())
}

///|
/// Every number times a constant.
pub fn Ctx::scale(
  self : Ctx,
  a : @tensor.Tensor,
  scale~ : Float = 1.0F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "scale")
  self.apply(op=Scale(scale), src=[a], ne=a.ne())
}

///|
/// `max(0, a)`.
pub fn Ctx::relu(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "relu")
  self.apply(op=Relu, src=[a], ne=a.ne())
}

///|
/// `exp(a)`.
pub fn Ctx::exp(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "exp")
  self.apply(op=Exp, src=[a], ne=a.ne())
}

///|
/// Natural logarithm `ln(a)`.
pub fn Ctx::log(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "log")
  self.apply(op=Log, src=[a], ne=a.ne())
}

///|
/// `tanh(a)`.
pub fn Ctx::tanh(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "tanh")
  self.apply(op=Tanh, src=[a], ne=a.ne())
}

///|
/// `-a`.
pub fn Ctx::neg(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "neg")
  self.apply(op=Neg, src=[a], ne=a.ne())
}

///|
/// `sqrt(a)`.
pub fn Ctx::sqrt(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "sqrt")
  self.apply(op=Sqrt, src=[a], ne=a.ne())
}

///|
/// Sum reduction along `axis`, collapsing that dimension to 1.
pub fn Ctx::sum(
  self : Ctx,
  a : @tensor.Tensor,
  axis~ : Int32 = 0,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "sum")
  if axis < 0 || axis >= a.ndim() {
    raise @tensor.Refused("sum axis \{axis} out of range for rank \{a.ndim()}")
  }
  let out_ne = a.ne()
  out_ne[axis] = 1
  self.apply(op=Sum(axis), src=[a], ne=out_ne)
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
/// `(a - mean(a)) / sqrt(variance(a) + eps)`, over the first dimension of every
/// row.
pub fn Ctx::norm(
  self : Ctx,
  a : @tensor.Tensor,
  eps~ : Float = 1.0e-5F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "norm")
  self.apply(op=Norm(eps), src=[a], ne=a.ne())
}

///|
/// Turns `a` at the positions in `pos`, which is an I32 value with one position
/// per token.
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
/// A soft maximum over the first dimension of every row, times `scale` first and
/// with `mask` added when there is one.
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
/// `silu(a) * gate`: what a gated feed-forward layer multiplies.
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
/// A copy of `a`.
pub fn Ctx::cpy(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  self.apply(op=Cpy, src=[a], ne=a.ne())
}

///|
/// `a` laid out contiguously. A value this library produced already is, so this
/// is a copy; it exists so a graph built elsewhere can say what it means.
pub fn Ctx::cont(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  self.apply(op=Cont, src=[a], ne=a.ne())
}

///|
/// Reorders the dimensions: result dimension `i` reads source dimension
/// `axes[i]`. Three or four axes; the ones left out keep their place.
pub fn Ctx::permute(
  self : Ctx,
  a : @tensor.Tensor,
  axes~ : Array[Int32],
) -> @tensor.Tensor raise @tensor.Refused {
  let rank = a.ndim()
  let target_rank = if axes.length() >= rank &&
    (axes.length() == 3 || axes.length() == 4) {
    axes.length()
  } else {
    rank
  }
  if axes.length() != target_rank {
    if rank <= 4 && axes.length() < 3 {
      raise @tensor.Refused(
        "permute takes three or four axes, \{axes.length()} given",
      )
    }
    raise @tensor.Refused(
      "permute expected \{target_rank} axes, \{axes.length()} given",
    )
  }
  let full = Array::make(target_rank, 0)
  for i, axis in axes {
    if axis < 0 || axis >= target_rank {
      raise @tensor.Refused(
        "permute axes run from 0 to \{target_rank - 1}; \{axis} is not one",
      )
    }
    full[i] = axis
  }
  for i in 0..<target_rank {
    for j in 0..<i {
      if full[i] == full[j] {
        raise @tensor.Refused(
          "permute needs each axis once; axes \{axes_text(axes)} repeats \{full[i]}",
        )
      }
    }
  }
  let out_ne = Array::make(target_rank, 1)
  for i in 0..<target_rank {
    out_ne[i] = a.dim(full[i])
  }
  self.apply(op=Permute(full), src=[a], ne=out_ne)
}

///|
/// Swaps the first two dimensions.
pub fn Ctx::transpose(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  let out_ne = if a.ndim() < 2 {
    [a.dim(1), a.dim(0)]
  } else {
    let arr = a.ne()
    let tmp = arr[0]
    arr[0] = arr[1]
    arr[1] = tmp
    arr
  }
  self.apply(op=Transpose, src=[a], ne=out_ne)
}

///|
/// The same elements under another shape.
pub fn Ctx::view(
  self : Ctx,
  a : @tensor.Tensor,
  ne~ : Array[Int32],
) -> @tensor.Tensor raise @tensor.Refused {
  self.reshape_as(a, ne, View(ne), "view")
}

///|
/// The same elements under another shape, for a caller changing the rank rather
/// than taking a view of a buffer.
pub fn Ctx::reshape(
  self : Ctx,
  a : @tensor.Tensor,
  ne~ : Array[Int32],
) -> @tensor.Tensor raise @tensor.Refused {
  self.reshape_as(a, ne, Reshape(ne), "reshape")
}

///|
fn Ctx::reshape_as(
  self : Ctx,
  a : @tensor.Tensor,
  ne : Array[Int32],
  op : Op,
  name : String,
) -> @tensor.Tensor raise @tensor.Refused {
  let want = @tensor.Tensor::new(dtype=a.dtype(), ne~)
  if want.n_elements() != a.n_elements() {
    raise @tensor.Refused(
      "\{name} keeps the count; \{a.shape_text()} holds \{a.n_elements()}, \{want.shape_text()} holds \{want.n_elements()}",
    )
  }
  self.apply(op~, src=[a], ne=want.ne())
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
/// Writes `src_rows` into `dst_table` at the indices named in `ids` (I32).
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
/// Elementwise clamp to `[lo, hi]`.
pub fn Ctx::clamp(
  self : Ctx,
  a : @tensor.Tensor,
  lo~ : Float,
  hi~ : Float,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(a, "clamp")
  self.apply(op=Clamp(lo, hi), src=[a], ne=a.ne())
}

///|
/// Elementwise conditional select: where `cond > 0` pick `a`, else `b`.
pub fn Ctx::where_(
  self : Ctx,
  cond : @tensor.Tensor,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(cond, "where_")
  need_f32(a, "where_")
  need_f32(b, "where_")
  need_same_shape(a, b, "where_")
  self.apply(op=Where, src=[cond, a, b], ne=a.ne())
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
/// 2D rotary position embedding for vision tokens (`pos_h`, `pos_w` in `positions`).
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
/// Online scaled dot-product attention with optional additive mask/ALiBi and
/// optional sliding `window` (`0` means full/unbounded).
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
/// Causal depthwise short convolution for Mamba/SSM blocks.
pub fn Ctx::ssm_conv(
  self : Ctx,
  x : @tensor.Tensor,
  weight : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "ssm_conv")
  need_f32(weight, "ssm_conv")
  self.apply(op=SsmConv, src=[x, weight], ne=x.ne())
}

///|
/// Selective state-space recurrence scan for Mamba-1/2 blocks:
/// `x[seq, d_inner]`, `dt[seq, d_inner]`, `a[d_state, d_inner]`,
/// `b[d_state, seq]`, `c[d_state, seq]` -> `[seq, d_inner]`.
pub fn Ctx::ssm_scan(
  self : Ctx,
  x : @tensor.Tensor,
  dt : @tensor.Tensor,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  c : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "ssm_scan")
  need_f32(dt, "ssm_scan")
  need_f32(a, "ssm_scan")
  need_f32(b, "ssm_scan")
  need_f32(c, "ssm_scan")
  self.apply(op=SsmScan, src=[x, dt, a, b, c], ne=x.ne())
}

///|
/// Unfolds 2D `[w, h, c]` patches into `[kh * kw * c, out_w * out_h]`.
pub fn Ctx::im2col(
  self : Ctx,
  x : @tensor.Tensor,
  kh~ : Int32,
  kw~ : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "im2col")
  let out_w = (x.dim(0) + 2 * pad - kw) / stride + 1
  let out_h = (x.dim(1) + 2 * pad - kh) / stride + 1
  let c = x.dim(2)
  if out_w < 1 || out_h < 1 {
    raise @tensor.Refused("im2col output spatial dimension < 1")
  }
  self.apply(op=Im2Col(kh, kw, stride, pad), src=[x], ne=[
    kw * kh * c,
    out_w * out_h,
  ])
}

///|
/// 1D convolution `x[len, c_in]` * `w[k, c_in, c_out]` -> `[out_len, c_out]`.
pub fn Ctx::conv_1d(
  self : Ctx,
  x : @tensor.Tensor,
  w : @tensor.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  groups~ : Int32 = 1,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "conv_1d")
  need_f32(w, "conv_1d")
  let out_len = (x.dim(0) + 2 * pad - w.dim(0)) / stride + 1
  if out_len < 1 {
    raise @tensor.Refused("conv_1d output length < 1")
  }
  self.apply(op=Conv1d(stride, pad, groups), src=[x, w], ne=[out_len, w.dim(2)])
}

///|
/// 2D convolution `x[w, h, c_in]` * `weight[kw, kh, c_in/g, c_out]` -> `[out_w, out_h, c_out]`.
pub fn Ctx::conv_2d(
  self : Ctx,
  x : @tensor.Tensor,
  weight : @tensor.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  dilation~ : Int32 = 1,
  groups~ : Int32 = 1,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "conv_2d")
  need_f32(weight, "conv_2d")
  let eff_kw = (weight.dim(0) - 1) * dilation + 1
  let eff_kh = (weight.dim(1) - 1) * dilation + 1
  let out_w = (x.dim(0) + 2 * pad - eff_kw) / stride + 1
  let out_h = (x.dim(1) + 2 * pad - eff_kh) / stride + 1
  if out_w < 1 || out_h < 1 {
    raise @tensor.Refused("conv_2d output spatial dimension < 1")
  }
  self.apply(op=Conv2d(stride, pad, dilation, groups), src=[x, weight], ne=[
    out_w,
    out_h,
    weight.dim(3),
  ])
}

///|
/// 2D pooling (`is_max=true` for max-pool, `false` for avg-pool).
pub fn Ctx::pool_2d(
  self : Ctx,
  x : @tensor.Tensor,
  kernel~ : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  is_max~ : Bool = true,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "pool_2d")
  let out_w = (x.dim(0) + 2 * pad - kernel) / stride + 1
  let out_h = (x.dim(1) + 2 * pad - kernel) / stride + 1
  if out_w < 1 || out_h < 1 {
    raise @tensor.Refused("pool_2d output spatial dimension < 1")
  }
  self.apply(op=Pool2d(kernel, stride, pad, is_max), src=[x], ne=[
    out_w,
    out_h,
    x.dim(2),
  ])
}

///|
/// Backward adjoint of `rms_norm`: `(x, grad_out) -> grad_x`.
pub fn Ctx::rms_norm_back(
  self : Ctx,
  x : @tensor.Tensor,
  grad_out : @tensor.Tensor,
  eps~ : Float = 1.0e-5F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "rms_norm_back")
  need_f32(grad_out, "rms_norm_back")
  need_same_shape(x, grad_out, "rms_norm_back")
  self.apply(op=RmsNormBack(eps), src=[x, grad_out], ne=x.ne())
}

///|
/// Backward adjoint of `silu`: `(x, grad_out) -> grad_x`.
pub fn Ctx::silu_back(
  self : Ctx,
  x : @tensor.Tensor,
  grad_out : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "silu_back")
  need_f32(grad_out, "silu_back")
  need_same_shape(x, grad_out, "silu_back")
  self.apply(op=SiluBack, src=[x, grad_out], ne=x.ne())
}

///|
/// Backward adjoint of `soft_max`: `(probs, grad_out) -> grad_logits`.
pub fn Ctx::softmax_back(
  self : Ctx,
  probs : @tensor.Tensor,
  grad_out : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(probs, "softmax_back")
  need_f32(grad_out, "softmax_back")
  need_same_shape(probs, grad_out, "softmax_back")
  self.apply(op=SoftmaxBack, src=[probs, grad_out], ne=probs.ne())
}

///|
/// Per-row cross-entropy loss between `logits[vocab, rows]` and I32 `targets[rows]`.
pub fn Ctx::cross_entropy_loss(
  self : Ctx,
  logits : @tensor.Tensor,
  targets : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(logits, "cross_entropy_loss")
  if targets.dtype() != @tensor.I32 {
    raise @tensor.Refused("cross_entropy_loss reads I32 target indices")
  }
  if logits.dim(1) != targets.dim(0) {
    raise @tensor.Refused("cross_entropy_loss row count mismatch")
  }
  self.apply(op=CrossEntropyLoss, src=[logits, targets], ne=[logits.dim(1)])
}

///|
fn axes_text(axes : Array[Int32]) -> String {
  let parts = []
  for i, axis in axes {
    if i > 0 {
      parts.push(", ")
    }
    parts.push(axis.to_string())
  }
  parts.join("")
}
