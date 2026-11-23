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
  let x = a.ne()
  let y = b.ne()
  for i in 0..<4 {
    if x[i] != y[i] {
      raise @tensor.Refused(
        "\{op} needs one shape; \{a.shape_text()} and \{b.shape_text()} differ in dimension \{i}",
      )
    }
  }
}

///|
/// `a[k, m] * b[k, n]` -> `[m, n]`, with `a` allowed to be quantised.
///
/// This is the shape a linear layer has: `a` holds the weights, one row of `k`
/// per output, and `b` holds a batch of `n` inputs of length `k`.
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
  let ane = a.ne()
  let bne = b.ne()
  if ane[0] != bne[0] {
    raise @tensor.Refused(
      "mul_mat needs the same inner length; \{a.shape_text()} and \{b.shape_text()} differ",
    )
  }
  self.apply(op=MulMat, src=[a, b], ne=[ane[1], bne[1], bne[2], bne[3]])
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
  let ane = a.ne()
  let count = ids.n_elements()
  self.apply(op=GetRows, src=[a, ids], ne=[ane[0], count, 1, 1])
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
  let ne = a.ne()
  if ne[0] % 2 != 0 {
    raise @tensor.Refused(
      "rope turns pairs of features; \{a.shape_text()} has an odd first dimension",
    )
  }
  let n_dims = if rope.n_dims == 0 { ne[0] } else { rope.n_dims }
  if n_dims % 2 != 0 || n_dims > ne[0] {
    raise @tensor.Refused(
      "rope turns \{n_dims} features of \{a.shape_text()}; it needs an even number, at most the first dimension",
    )
  }
  if pos.n_elements() != ne[2] {
    raise @tensor.Refused(
      "rope has \{pos.n_elements()} positions for \{ne[2]} tokens",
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
  self.apply(op=Rope(cfg), src=[a, pos], ne~)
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
  if axes.length() < 3 || axes.length() > 4 {
    raise @tensor.Refused(
      "permute takes three or four axes, \{axes.length()} given",
    )
  }
  let full = Array::make(4, 0)
  for i in 0..<4 {
    full[i] = i
  }
  for i, axis in axes {
    if axis < 0 || axis > 3 {
      raise @tensor.Refused("permute axes run from 0 to 3; \{axis} is not one")
    }
    full[i] = axis
  }
  for i in 0..<4 {
    for j in 0..<i {
      if full[i] == full[j] {
        raise @tensor.Refused(
          "permute needs each axis once; axes \{axes_text(axes)} repeats \{full[i]}",
        )
      }
    }
  }
  let ne = a.ne()
  self.apply(op=Permute(full), src=[a], ne=[
    ne[full[0]],
    ne[full[1]],
    ne[full[2]],
    ne[full[3]],
  ])
}

///|
/// Swaps the first two dimensions.
pub fn Ctx::transpose(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  let ne = a.ne()
  self.apply(op=Transpose, src=[a], ne=[ne[1], ne[0], ne[2], ne[3]])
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
  let ne = a.ne()
  if ne[2] != 1 || ne[3] != 1 {
    raise @tensor.Refused("argmax reads a matrix; \{a.shape_text()} is not one")
  }
  self.apply(op=ArgMax, src=[a], ne=[ne[1], 1, 1, 1])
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
