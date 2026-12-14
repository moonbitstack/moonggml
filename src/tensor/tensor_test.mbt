// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "a shape keeps exact N-D rank and padded ne4, and strides follow" {
  let t = @tensor.Tensor::new(dtype=@tensor.F32, ne=[8, 4], name="w")
  assert_eq(t.ne(), [8, 4])
  assert_eq(t.ne4(), [8, 4, 1, 1])
  assert_eq(t.nb(), [4, 32])
  assert_eq(t.n_elements(), 32)
  assert_eq(t.byte_len(), 128)
  assert_eq(t.shape_text(), "8x4")
  assert_eq(t.name(), "w")
}

///|
test "a quantised tensor strides in blocks" {
  let t = @tensor.Tensor::new(dtype=@tensor.Q4_0, ne=[64, 2])
  assert_eq(t.nb(), [18, 36])
  assert_eq(t.byte_len(), 72)
  assert_eq(t.is_quantized(), true)
}

///|
test "a float tensor holds what it was given" {
  let values = [1.0F, -2.5F, 3.25F]
  let t = @tensor.Tensor::from_f32(ne=[3], data=values)
  assert_eq(t.to_f32(), values)
  assert_eq(t.f32_at(1), -2.5F)
  assert_eq(t.is_contiguous(), true)
}

///|
test "an integer tensor holds whole numbers" {
  let t = @tensor.Tensor::from_i32(ne=[3], data=[7, -1, 42])
  assert_eq(t.to_i32(), [7, -1, 42])
  assert_eq(t.byte_len(), 12)
}

///|
test "a value built from bytes is not copied into another buffer" {
  let image = FixedArray::make(8, b'\x00')
  @tensor.write_f32_at(image, 0, 1.5F)
  @tensor.write_f32_at(image, 1, -0.5F)
  let t = @tensor.Tensor::of_image(dtype=@tensor.F32, ne=[2], image~)
  @tensor.write_f32_at(image, 0, 4.0F)
  assert_eq(t.f32_at(0), 4.0F)
}

///|
test "a shape of no dimensions is refused" {
  let mut said = ""
  try {
    let _ = @tensor.Tensor::new(dtype=@tensor.F32, ne=[])
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "a tensor has at least one dimension")
}

///|
test "higher-rank 5D and 8D tensors store exact shapes without 4D ceiling" {
  let t5 = @tensor.Tensor::new(dtype=@tensor.F32, ne=[2, 2, 2, 2, 2])
  assert_eq(t5.ndim(), 5)
  assert_eq(t5.n_elements(), 32)
  let t8 = @tensor.Tensor::new(dtype=@tensor.F32, ne=[2, 1, 2, 1, 2, 1, 2, 1])
  assert_eq(t8.ndim(), 8)
  assert_eq(t8.n_elements(), 16)
  assert_eq(t8.dim(6), 2)
  assert_eq(t8.dim(9), 1)
}

///|
test "an empty dimension is refused" {
  let mut said = ""
  try {
    let _ = @tensor.Tensor::new(dtype=@tensor.F32, ne=[4, 0])
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "dimension 1 of \"\" is 0")
}

///|
test "numbers that do not fill the shape are refused" {
  let mut said = ""
  try {
    let _ = @tensor.Tensor::from_f32(ne=[4], data=[1.0F, 2.0F])
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "4 holds 4 values, 2 given")
}

///|
test "a quantised row that does not fill a block is refused" {
  let mut said = ""
  try {
    let _ = @tensor.Tensor::new(dtype=@tensor.Q5_0, ne=[40])
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "Q5_0 rows hold 32 elements each; 40 does not fill one")
}

///|
test "a tensor without numbers says so" {
  let t = @tensor.Tensor::new(dtype=@tensor.F32, ne=[4], name="later")
  let mut said = ""
  try {
    let _ = t.image()
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "tensor \"later\" has no storage; it has not run yet")
}

///|
test "a copy of a tensor keeps its storage" {
  let t = @tensor.Tensor::from_f32(ne=[2], data=[1.0F, 2.0F], name="a")
  let renamed = t.with_name(name="b")
  assert_eq(renamed.name(), "b")
  assert_eq(renamed.to_f32(), [1.0F, 2.0F])
}

///|
test "the debug form names the type, the shape and the name" {
  let t = @tensor.Tensor::from_f32(
    ne=[2, 3],
    data=Array::make(6, 0.0F),
    name="w",
  )
  debug_inspect(t, content="F32[2, 3] \"w\"")
}

///|
test "zero-copy slice, transpose, permute, reshape, broadcast views and materialize" {
  let base = @tensor.Tensor::from_f32(
    ne=[3, 2],
    data=[1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F],
    name="base",
  )
  let tr = base.transpose_view()
  assert_eq(tr.aliases(base), true)
  assert_eq(tr.is_contiguous(), false)
  assert_eq(tr.ne(), [2, 3])
  assert_eq(tr.to_f32(), [1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F])

  let mat = tr.materialize()
  assert_eq(mat.is_contiguous(), true)
  assert_eq(mat.aliases(base), false)
  assert_eq(mat.to_f32(), [1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F])

  let sl = base.slice_view(starts=[1, 0], sizes=[2, 2])
  assert_eq(sl.aliases(base), true)
  assert_eq(sl.to_f32(), [2.0F, 3.0F, 5.0F, 6.0F])

  let pm = base.permute_view(axes=[1, 0])
  assert_eq(pm.to_f32(), [1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F])

  let rs = base.reshape_view(ne=[2, 3])
  assert_eq(rs.aliases(base), true)
  assert_eq(rs.ne(), [2, 3])

  let row = @tensor.Tensor::from_f32(ne=[3, 1], data=[10.0F, 20.0F, 30.0F])
  let bc = row.broadcast_view(ne=[3, 2])
  assert_eq(bc.aliases(row), true)
  assert_eq(bc.to_f32(), [10.0F, 20.0F, 30.0F, 10.0F, 20.0F, 30.0F])
}

///|
test "donate marks in-place eligibility and moonvec bridge roundtrips" {
  let t = @tensor.Tensor::from_f32(ne=[2, 2], data=[1.0F, 2.0F, 3.0F, 4.0F]).donate()
  assert_eq(t.is_donated(), true)
  let arr = t.to_ndarray()
  assert_eq(arr.shape(), [2, 2])
  let back = @tensor.Tensor::from_ndarray(arr, name="back")
  assert_eq(back.to_f32(), [1.0F, 2.0F, 3.0F, 4.0F])
}

///|
test "Exceeded and Broken errors format cleanly" {
  let ex : @tensor.Exceeded = @tensor.Exceeded(limit=64, got=128, what="arena")
  assert_eq(Show::to_string(ex), "arena exceeded limit 64 (got 128)")
  let br : @tensor.Broken = @tensor.Broken("smt check failed")
  assert_eq(Show::to_string(br), "smt check failed")
}
