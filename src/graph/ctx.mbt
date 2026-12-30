// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Builds a graph.
///
/// Every method here reads values and returns a new one; nothing is written in
/// place. Shapes and types are checked as the graph is built.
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
      return known
    }
  }
  self.graph.inputs.push(tensor)
  tensor
}

///|
/// An input whose numbers are all zero, for a caller that fills them at run time.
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
/// A copy of `a`.
pub fn Ctx::cpy(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  self.apply(op=Cpy, src=[a], ne=a.ne())
}

///|
/// `a` laid out contiguously.
pub fn Ctx::cont(
  self : Ctx,
  a : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  self.apply(op=Cont, src=[a], ne=a.ne())
}

///|
/// Reorders the dimensions: result dimension `i` reads source dimension `axes[i]`.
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
/// The same elements under another shape, changing rank.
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
