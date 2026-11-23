// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "a shape is padded to four dimensions and the strides follow" {
  let t = @tensor.Tensor::new(dtype=@tensor.F32, ne=[8, 4], name="w")
  assert_eq(t.ne(), [8, 4, 1, 1])
  assert_eq(t.nb(), [4, 32, 128, 128])
  assert_eq(t.n_elements(), 32)
  assert_eq(t.byte_len(), 128)
  assert_eq(t.shape_text(), "8x4")
  assert_eq(t.name(), "w")
}

///|
test "a quantised tensor strides in blocks" {
  let t = @tensor.Tensor::new(dtype=@tensor.Q4_0, ne=[64, 2])
  assert_eq(t.nb(), [18, 36, 72, 72])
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
test "five dimensions are refused" {
  let mut said = ""
  try {
    let _ = @tensor.Tensor::new(dtype=@tensor.F32, ne=[2, 2, 2, 2, 2])
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "a tensor has at most four dimensions, 5 given")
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
  debug_inspect(t, content="F32[2, 3, 1, 1] \"w\"")
}
