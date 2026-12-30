// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
