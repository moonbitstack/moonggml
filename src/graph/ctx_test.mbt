// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn f32(
  ne : Array[Int32],
  value : Float,
) -> @tensor.Tensor raise @tensor.Refused {
  let mut count = 1
  for n in ne {
    count = count * n
  }
  @tensor.Tensor::from_f32(ne~, data=Array::make(count, value))
}

///|
fn refused(what : () -> Unit raise @tensor.Refused) -> String {
  try {
    what()
    ""
  } catch {
    @tensor.Refused(message) => message
  }
}

///|
test "a matrix product takes the outer dimensions" {
  let ctx = @graph.Ctx::new()
  let a = ctx.input(f32([8, 4], 1.0F))
  let b = ctx.input(f32([8, 5], 1.0F))
  let out = ctx.mul_mat(a, b)
  assert_eq(out.ne(), [4, 5])
  assert_eq(out.dtype(), @tensor.F32)
  assert_eq(ctx.graph().len(), 1)
  assert_eq(ctx.graph().inputs().length(), 2)
  assert_eq(ctx.graph().summary(), "mul_mat")
}

///|
test "a matrix product needs one inner length" {
  let ctx = @graph.Ctx::new()
  let a = ctx.input(f32([8, 4], 1.0F))
  let b = ctx.input(f32([9, 5], 1.0F))
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused { let _ = ctx.mul_mat(a, b) }),
    "mul_mat needs the same inner length; 8x4 and 9x5 differ",
  )
}

///|
test "a matrix product needs a float weight" {
  let ctx = @graph.Ctx::new()
  let a = ctx.input(
    @tensor.Tensor::from_i32(ne=[8, 4], data=Array::make(32, 0)),
  )
  let b = ctx.input(f32([8, 5], 1.0F))
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused { let _ = ctx.mul_mat(a, b) }),
    "mul_mat needs a float weight; I32 is not one",
  )
}

///|
test "a gather takes the row count from the numbers it gathers" {
  let ctx = @graph.Ctx::new()
  let table = ctx.input(f32([8, 5], 1.0F))
  let ids = ctx.input(@tensor.Tensor::from_i32(ne=[3], data=[0, 1, 2]))
  assert_eq(ctx.get_rows(table, ids).ne(), [8, 3])
}

///|
test "a gather needs whole numbers" {
  let ctx = @graph.Ctx::new()
  let table = ctx.input(f32([8, 5], 1.0F))
  let ids = ctx.input(f32([3], 0.0F))
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused {
      let _ = ctx.get_rows(table, ids)
    }),
    "get_rows reads row numbers from I32; F32 given",
  )
}

///|
test "element wise operations keep the shape and need it to match" {
  let ctx = @graph.Ctx::new()
  let a = ctx.input(f32([4, 3], 1.0F))
  let b = ctx.input(f32([4, 3], 2.0F))
  assert_eq(ctx.add(a, b).ne(), [4, 3])
  assert_eq(ctx.mul(a, b).ne(), [4, 3])
  let other = ctx.input(f32([4, 4], 1.0F))
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused { let _ = ctx.add(a, other) }),
    "add needs one shape; 4x3 and 4x4 differ in dimension 1",
  )
}

///|
test "a rotation turns pairs of the first dimension" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(f32([64, 2, 3], 1.0F))
  let pos = ctx.input(@tensor.Tensor::from_i32(ne=[3], data=[0, 1, 2]))
  let out = ctx.rope(x, pos)
  assert_eq(out.ne(), [64, 2, 3])
  // The default leaves the number of turned features to the first dimension.
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused { let _ = ctx.rope(x, pos) }),
    "",
  )
}

///|
test "a rotation needs an even first dimension" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(f32([63, 2, 2], 1.0F))
  let pos = ctx.input(@tensor.Tensor::from_i32(ne=[2], data=[0, 1]))
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused { let _ = ctx.rope(x, pos) }),
    "rope turns pairs of features; 63x2x2 has an odd first dimension",
  )
}

///|
test "a rotation needs one position per token" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(f32([64, 2, 3], 1.0F))
  let pos = ctx.input(@tensor.Tensor::from_i32(ne=[2], data=[0, 1]))
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused { let _ = ctx.rope(x, pos) }),
    "rope has 2 positions for 3 tokens",
  )
}

///|
test "a rotation turns no more features than there are" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(f32([32, 1, 1], 1.0F))
  let pos = ctx.input(@tensor.Tensor::from_i32(ne=[1], data=[0]))
  let cfg : @graph.Rope = {
    n_dims: 64,
    mode: @graph.Norm,
    freq_base: 10000.0F,
    freq_scale: 1.0F,
    ext_factor: 0.0F,
    attn_factor: 1.0F,
    beta_fast: 32.0F,
    beta_slow: 1.0F,
    n_ctx_orig: 4096,
  }
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused {
      let _ = ctx.rope(x, pos, rope=cfg)
    }),
    "rope turns 64 features of 32; it needs an even number, at most the first dimension",
  )
}

///|
test "a soft maximum takes a mask of the same shape" {
  let ctx = @graph.Ctx::new()
  let a = ctx.input(f32([8, 2], 1.0F))
  let mask = ctx.input(f32([8, 3], 0.0F))
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused {
      let _ = ctx.soft_max(a, mask~)
    }),
    "soft_max needs one shape; 8x2 and 8x3 differ in dimension 1",
  )
}

///|
test "a permutation names every dimension once" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(f32([3, 4, 5], 1.0F))
  assert_eq(ctx.permute(x, axes=[1, 2, 0]).ne(), [4, 5, 3])
  assert_eq(ctx.permute(x, axes=[2, 0, 1, 3]).ne(), [5, 3, 4, 1])
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused {
      let _ = ctx.permute(x, axes=[1, 1, 2])
    }),
    "permute needs each axis once; axes 1, 1, 2 repeats 1",
  )
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused {
      let _ = ctx.permute(x, axes=[0, 1])
    }),
    "permute takes three or four axes, 2 given",
  )
}

///|
test "a transpose swaps the first two dimensions" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(f32([3, 4], 1.0F))
  assert_eq(ctx.transpose(x).ne(), [4, 3])
}

///|
test "a view keeps the count of elements" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(f32([2, 3, 4], 1.0F))
  assert_eq(ctx.view(x, ne=[6, 4]).ne(), [6, 4])
  assert_eq(ctx.reshape(x, ne=[4, 6]).ne(), [4, 6])
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused {
      let _ = ctx.view(x, ne=[5, 5])
    }),
    "view keeps the count; 2x3x4 holds 24, 5x5 holds 25",
  )
}

///|
test "an argmax reads a matrix and answers one number per row" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(f32([50, 3], 0.0F))
  let out = ctx.argmax(x)
  assert_eq(out.ne(), [3])
  assert_eq(out.dtype(), @tensor.I32)
  let cube = ctx.input(f32([4, 4, 4], 0.0F))
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused { let _ = ctx.argmax(cube) }),
    "argmax reads a matrix; 4x4x4 is not one",
  )
}

///|
test "an input offers itself once" {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32(ne=[2], data=[1.0F, 2.0F], name="a")
  let first = ctx.input(a)
  let second = ctx.input(a)
  assert_eq(ctx.graph().inputs().length(), 1)
  assert_eq(physical_equal(first, second), true)
}

///|
test "an input without numbers is refused" {
  let ctx = @graph.Ctx::new()
  let empty = @tensor.Tensor::new(dtype=@tensor.F32, ne=[2], name="a")
  assert_eq(
    refused(fn() -> Unit raise @tensor.Refused { let _ = ctx.input(empty) }),
    "input \"a\" has no numbers; build it with Tensor::from_f32 or Ctx::zeros",
  )
}

///|
test "zeros makes an input with a place to fill" {
  let ctx = @graph.Ctx::new()
  let cache = ctx.zeros(dtype=@tensor.F32, ne=[4, 2], name="cache")
  assert_eq(cache.to_f32(), [0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F])
  assert_eq(ctx.graph().inputs().length(), 1)
}

///|
test "a graph keeps the values a caller asks for" {
  let ctx = @graph.Ctx::new()
  let a = ctx.input(f32([4], 1.0F))
  let out = ctx.silu(a)
  let _ = ctx.output(out)
  assert_eq(ctx.graph().outputs().length(), 1)
}

///|
test "a context builds the graph in the order it was told" {
  let ctx = @graph.Ctx::new()
  let a = ctx.input(f32([4], 1.0F))
  let b = ctx.silu(a)
  let _ = ctx.rms_norm(b)
  assert_eq(ctx.graph().summary(), "silu -> rms_norm")
  assert_eq(ctx.graph().node(1).op().name(), "rms_norm")
  assert_eq(ctx.graph().node(0).src().length(), 1)
  assert_eq(ctx.graph().node(1).dst().shape_text(), "4")
}

///|
test "new elementwise, reduction and donate ops build exact shapes" {
  let ctx = @graph.Ctx::new()
  let a = ctx.donate(f32([4, 3], 2.0F))
  let b = ctx.input(f32([4, 3], 1.0F))
  assert_eq(a.is_donated(), true)
  assert_eq(ctx.sub(a, b).ne(), [4, 3])
  assert_eq(ctx.div(a, b).ne(), [4, 3])
  assert_eq(ctx.relu(a).ne(), [4, 3])
  assert_eq(ctx.exp(a).ne(), [4, 3])
  assert_eq(ctx.log(a).ne(), [4, 3])
  assert_eq(ctx.tanh(a).ne(), [4, 3])
  assert_eq(ctx.neg(a).ne(), [4, 3])
  assert_eq(ctx.sqrt(a).ne(), [4, 3])
  assert_eq(ctx.sum(a, axis=0).ne(), [1, 3])
  assert_eq(ctx.sum(a, axis=1).ne(), [4, 1])
}
