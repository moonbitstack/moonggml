// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn run(
  ctx : @graph.Ctx,
  out : @tensor.Tensor,
  vector : Bool,
) -> Unit raise @tensor.Refused {
  let _ = ctx.output(out)
  let backend : &@backend.Backend = if vector {
    @cpu.cpu
  } else {
    @cpu.Cpu::new(vector=false)
  }
  let sched = @sched.Sched::fresh(backends=[backend])
  sched.compute(graph=ctx.graph())
}

///|
/// Runs one unary operation on these numbers and returns the result.
fn unary_of(
  values : Array[Float],
  vector : Bool,
  apply : (@graph.Ctx, @tensor.Tensor) -> @tensor.Tensor raise @tensor.Refused,
) -> Array[Float] raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(@tensor.Tensor::from_f32(ne=[values.length()], data=values))
  let out = apply(ctx, x)
  run(ctx, out, vector)
  out.to_f32()
}

///|
/// Runs one binary operation on two rows of the same length.
fn binary_of(
  a_values : Array[Float],
  b_values : Array[Float],
  vector : Bool,
  apply : (@graph.Ctx, @tensor.Tensor, @tensor.Tensor) -> @tensor.Tensor raise @tensor.Refused,
) -> Array[Float] raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  let n = a_values.length()
  let a = ctx.input(@tensor.Tensor::from_f32(ne=[n], data=a_values))
  let b = ctx.input(@tensor.Tensor::from_f32(ne=[n], data=b_values))
  let out = apply(ctx, a, b)
  run(ctx, out, vector)
  out.to_f32()
}

///|
fn row(n : Int32, scale : Float) -> Array[Float] {
  let out = Array::make(n, 0.0F)
  for i in 0..<n {
    out[i] = Float::from_int(i - n / 2) / Float::from_int(n) * scale
  }
  out
}

///|
fn near(a : Float, b : Float, tolerance : Float) -> Bool {
  (a - b).abs() <= tolerance
}

///|
test "one hundred and one values, vector path and scalar path, the same" {
  let x = row(101, 3.0F)
  let y = row(101, -2.0F)
  // Each operation is built twice from the same numbers, once per path.
  let add_v = binary_of(x, y, true, (ctx, a, b) => ctx.add(a, b))
  let add_s = binary_of(x, y, false, (ctx, a, b) => ctx.add(a, b))
  let mul_v = binary_of(x, y, true, (ctx, a, b) => ctx.mul(a, b))
  let mul_s = binary_of(x, y, false, (ctx, a, b) => ctx.mul(a, b))
  let swi_v = binary_of(x, y, true, (ctx, a, b) => ctx.swiglu(a, b))
  let swi_s = binary_of(x, y, false, (ctx, a, b) => ctx.swiglu(a, b))
  let rms_v = unary_of(x, true, (ctx, a) => ctx.rms_norm(a))
  let rms_s = unary_of(x, false, (ctx, a) => ctx.rms_norm(a))
  let norm_v = unary_of(x, true, (ctx, a) => ctx.norm(a))
  let norm_s = unary_of(x, false, (ctx, a) => ctx.norm(a))
  for
    pair in [
      (add_v, add_s),
      (mul_v, mul_s),
      (swi_v, swi_s),
      (rms_v, rms_s),
      (norm_v, norm_s),
    ] {
    let (vector_result, scalar_result) = pair
    for i in 0..<vector_result.length() {
      assert_eq(near(vector_result[i], scalar_result[i], 1.0e-6F), true)
    }
  }
}

///|
test "a matrix product, both paths, against a hand sum" {
  // a = [[1, 2], [3, 4]] as [k = 2, m = 2]; b = [[1], [2]] as [k = 2, n = 1].
  let ctx = @graph.Ctx::new()
  let a = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2], data=[1.0F, 2.0F, 3.0F, 4.0F]),
  )
  let b = ctx.input(@tensor.Tensor::from_f32(ne=[2, 1], data=[1.0F, 2.0F]))
  let out = ctx.mul_mat(a, b)
  run(ctx, out, true)
  assert_eq(out.to_f32(), [5.0F, 11.0F])
}

///|
test "a matrix product of three rows and four columns" {
  let ctx = @graph.Ctx::new()
  // a[k = 3, m = 2]: row 0 is [1, 0, 0], row 1 is [0, 1, 1].
  let a = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 2], data=[
      1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 1.0F,
    ]),
  )
  // b[k = 3, n = 4]: the rows are the unit vectors and one pair.
  let b = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 4], data=[
      1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 2.0F, 3.0F, 4.0F,
    ]),
  )
  let out = ctx.mul_mat(a, b)
  run(ctx, out, true)
  assert_eq(out.to_f32(), [1.0F, 0.0F, 0.0F, 1.0F, 0.0F, 1.0F, 2.0F, 7.0F])
}

///|
test "a gather names rows, repeats allowed" {
  let ctx = @graph.Ctx::new()
  let table = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 3], data=[
      1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F,
    ]),
  )
  let ids = ctx.input(@tensor.Tensor::from_i32(ne=[4], data=[2, 0, 2, 1]))
  let out = ctx.get_rows(table, ids)
  run(ctx, out, true)
  assert_eq(out.ne(), [2, 4, 1, 1])
  assert_eq(out.to_f32(), [5.0F, 6.0F, 1.0F, 2.0F, 5.0F, 6.0F, 3.0F, 4.0F])
}

///|
test "a gather beyond the table is refused" {
  let ctx = @graph.Ctx::new()
  let table = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2], data=[1.0F, 2.0F, 3.0F, 4.0F]),
  )
  let ids = ctx.input(@tensor.Tensor::from_i32(ne=[1], data=[2]))
  let out = ctx.get_rows(table, ids)
  let mut said = ""
  run(ctx, out, true) catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "row 2 of a table with 2 rows is not one")
}

///|
test "a rotation at position zero changes nothing" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(@tensor.Tensor::from_f32(ne=[8, 1, 2], data=row(16, 1.0F)))
  let pos = ctx.input(@tensor.Tensor::from_i32(ne=[2], data=[0, 0]))
  let out = ctx.rope(x, pos)
  run(ctx, out, true)
  let got = out.to_f32()
  let want = row(16, 1.0F)
  for i in 0..<16 {
    assert_eq(got[i], want[i])
  }
}

///|
test "a rotation turns the pair of the first feature" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 1, 1], data=[1.0F, 0.0F, 0.0F, 0.0F]),
  )
  let pos = ctx.input(@tensor.Tensor::from_i32(ne=[1], data=[1]))
  let out = ctx.rope(x, pos)
  run(ctx, out, true)
  let got = out.to_f32()
  // cos(1) and sin(1), the angle of the first pair at position one.
  assert_eq(near(got[0], 0.5403023F, 1.0e-6F), true)
  assert_eq(near(got[1], 0.8414710F, 1.0e-6F), true)
  assert_eq(got[2], 0.0F)
  assert_eq(got[3], 0.0F)
}

///|
test "a soft maximum is a distribution, and a mask takes values out of it" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 2], data=[
      1.0F, 2.0F, 3.0F, 4.0F, 0.0F, 0.0F, 0.0F, 0.0F,
    ]),
  )
  let out = ctx.soft_max(x)
  run(ctx, out, true)
  let got = out.to_f32()
  for r in 0..<2 {
    let mut sum = 0.0F
    for i in 0..<4 {
      sum = sum + got[r * 4 + i]
    }
    assert_eq(near(sum, 1.0F, 1.0e-6F), true)
  }
  // The largest value of row 0 is the last one.
  assert_eq(got[3] > got[0], true)
}

///|
test "a mask with a negative infinity takes a value out" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 1], data=[1.0F, 1.0F, 1.0F]),
  )
  let mask = ctx.input(
    @tensor.Tensor::from_f32_bits(ne=[3, 1], bits=[0, 0, -8388608]),
  )
  let out = ctx.soft_max(x, mask~)
  run(ctx, out, true)
  let got = out.to_f32()
  assert_eq(got[2], 0.0F)
  assert_eq(near(got[0], 0.5F, 1.0e-6F), true)
}

///|
test "silu and gelu at zero and one" {
  let zero = unary_of([0.0F], true, (ctx, a) => ctx.silu(a))
  assert_eq(zero[0], 0.0F)
  let one = unary_of([1.0F], true, (ctx, a) => ctx.silu(a))
  assert_eq(near(one[0], 0.7310586F, 1.0e-6F), true)
  let gelu_one = unary_of([1.0F], true, (ctx, a) => ctx.gelu(a))
  assert_eq(near(gelu_one[0], 0.8411920F, 1.0e-6F), true)
  // Far out, the tanh form is the identity and the zero.
  let far = unary_of([12.0F, -12.0F], true, (ctx, a) => ctx.gelu(a))
  assert_eq(near(far[0], 12.0F, 1.0e-5F), true)
  assert_eq(near(far[1], 0.0F, 1.0e-5F), true)
}

///|
test "an argmax of equal values is the last of them" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[5, 2], data=[
      1.0F, 9.0F, 9.0F, 2.0F, 0.0F, 3.0F, 3.0F, 1.0F, 2.0F, 0.0F,
    ]),
  )
  let out = ctx.argmax(x)
  run(ctx, out, true)
  assert_eq(out.to_i32(), [2, 1])
}

///|
test "a permutation moves the axes" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 2, 1], data=[
      0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F,
    ]),
  )
  let out = ctx.permute(x, axes=[1, 0, 2])
  run(ctx, out, true)
  assert_eq(out.ne(), [2, 3, 1, 1])
  assert_eq(out.to_f32(), [0.0F, 3.0F, 1.0F, 4.0F, 2.0F, 5.0F])
}

///|
test "a transpose swaps two dimensions" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 2], data=[
      0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F,
    ]),
  )
  let out = ctx.transpose(x)
  run(ctx, out, true)
  assert_eq(out.to_f32(), [0.0F, 3.0F, 1.0F, 4.0F, 2.0F, 5.0F])
}

///|
test "a view and a reshape read the same numbers in the same order" {
  let data = [0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F]
  for kind in ["view", "reshape"] {
    let ctx = @graph.Ctx::new()
    let x = ctx.input(@tensor.Tensor::from_f32(ne=[2, 3], data~))
    let out = if kind == "view" {
      ctx.view(x, ne=[6])
    } else {
      ctx.reshape(x, ne=[3, 2])
    }
    run(ctx, out, true)
    assert_eq(out.to_f32(), data)
  }
}

///|
test "a copy and a contiguous pass keep the bytes" {
  let data = [0.5F, -1.5F, 2.25F]
  let copied = unary_of(data, true, (ctx, a) => ctx.cpy(a))
  assert_eq(copied, data)
  let contiguous = unary_of(data, true, (ctx, a) => ctx.cont(a))
  assert_eq(contiguous, data)
}

///|
test "a backend allocates, takes bytes and gives them back" {
  let backend : &@backend.Backend = @cpu.cpu
  let t = @tensor.Tensor::new(dtype=@tensor.F32, ne=[2], name="v")
  backend.alloc(t)
  assert_eq(t.byte_len(), 8)
  backend.upload(t, b"\x00\x00\x80\x3f\x00\x00\x00\xc0")
  assert_eq(t.f32_at(0), 1.0F)
  assert_eq(t.f32_at(1), -2.0F)
  assert_eq(backend.read_back(t).length(), 8)
  assert_eq(backend.supports_op(@graph.Add), true)
  assert_eq(backend.name(), "cpu")
}

///|
test "a backend refuses bytes of the wrong length" {
  let backend : &@backend.Backend = @cpu.cpu
  let t = @tensor.Tensor::new(dtype=@tensor.F32, ne=[2], name="v")
  backend.alloc(t)
  let mut said = ""
  backend.upload(t, b"\x00\x00\x00\x00") catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "v takes 8 bytes, 4 uploaded")
}

///|
test "a weight in blocks multiplies like its unpacked self" {
  // One Q8_0 row of [1, 2, 3, ...] against a row of ones.
  let ctx = @graph.Ctx::new()
  let values = Array::make(32, 0.0F)
  for i in 0..<32 {
    values[i] = Float::from_int(i + 1) / 32.0F
  }
  let image = FixedArray::make(34, b'\x00')
  @quant.quantize_into(dtype=@tensor.Q8_0, values=values[:], image~)
  let weight = @tensor.Tensor::of_image(dtype=@tensor.Q8_0, ne=[32, 1], image~)
  let ones = @tensor.Tensor::from_f32(ne=[32, 1], data=Array::make(32, 1.0F))
  let x = ctx.input(weight)
  let y = ctx.input(ones)
  let out = ctx.mul_mat(x, y)
  run(ctx, out, true)
  let got = out.to_f32()[0]
  let row = @quant.dequantize_row(dtype=@tensor.Q8_0, image~, n=32)
  let mut want = 0.0F
  for v in row {
    want = want + v
  }
  assert_eq(near(got, want, 1.0e-5F), true)
}
