// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The sum of `n` products, over two runs of floats that start `a_at` and `b_at`
/// bytes into their images.
fn dot_f32(
  a : FixedArray[Byte],
  a_at : Int32,
  b : FixedArray[Byte],
  b_at : Int32,
  n : Int32,
  vector : Bool,
) -> Float {
  if vector && n >= 4 {
    let mut acc = @simd.f32x4_splat(0.0F)
    let mut i = 0
    while i + 4 <= n {
      let va = @simd.v128_load(a, a_at + i * 4)
      let vb = @simd.v128_load(b, b_at + i * 4)
      acc = @simd.f32x4_add(acc, @simd.f32x4_mul(va, vb))
      i = i + 4
    }
    let mut sum = @simd.f32x4_extract_lane(acc, 0) +
      @simd.f32x4_extract_lane(acc, 1) +
      @simd.f32x4_extract_lane(acc, 2) +
      @simd.f32x4_extract_lane(acc, 3)
    while i < n {
      sum = sum +
        @tensor.read_f32_at(a, a_at / 4 + i) *
        @tensor.read_f32_at(b, b_at / 4 + i)
      i = i + 1
    }
    sum
  } else {
    let mut sum = 0.0F
    for i in 0..<n {
      sum = sum +
        @tensor.read_f32_at(a, a_at / 4 + i) *
        @tensor.read_f32_at(b, b_at / 4 + i)
    }
    sum
  }
}

///|
/// `dst = a + b`.
fn add_f32(
  dst : FixedArray[Byte],
  d_at : Int32,
  a : FixedArray[Byte],
  a_at : Int32,
  b : FixedArray[Byte],
  b_at : Int32,
  n : Int32,
  vector : Bool,
) -> Unit {
  if vector && n >= 4 {
    let mut i = 0
    while i + 4 <= n {
      @simd.v128_store(
        dst,
        d_at + i * 4,
        @simd.f32x4_add(
          @simd.v128_load(a, a_at + i * 4),
          @simd.v128_load(b, b_at + i * 4),
        ),
      )
      i = i + 4
    }
    while i < n {
      @tensor.write_f32_at(
        dst,
        d_at / 4 + i,
        @tensor.read_f32_at(a, a_at / 4 + i) +
        @tensor.read_f32_at(b, b_at / 4 + i),
      )
      i = i + 1
    }
  } else {
    for i in 0..<n {
      @tensor.write_f32_at(
        dst,
        d_at / 4 + i,
        @tensor.read_f32_at(a, a_at / 4 + i) +
        @tensor.read_f32_at(b, b_at / 4 + i),
      )
    }
  }
}

///|
/// `dst = a * b`.
fn mul_f32(
  dst : FixedArray[Byte],
  d_at : Int32,
  a : FixedArray[Byte],
  a_at : Int32,
  b : FixedArray[Byte],
  b_at : Int32,
  n : Int32,
  vector : Bool,
) -> Unit {
  if vector && n >= 4 {
    let mut i = 0
    while i + 4 <= n {
      @simd.v128_store(
        dst,
        d_at + i * 4,
        @simd.f32x4_mul(
          @simd.v128_load(a, a_at + i * 4),
          @simd.v128_load(b, b_at + i * 4),
        ),
      )
      i = i + 4
    }
    while i < n {
      @tensor.write_f32_at(
        dst,
        d_at / 4 + i,
        @tensor.read_f32_at(a, a_at / 4 + i) *
        @tensor.read_f32_at(b, b_at / 4 + i),
      )
      i = i + 1
    }
  } else {
    for i in 0..<n {
      @tensor.write_f32_at(
        dst,
        d_at / 4 + i,
        @tensor.read_f32_at(a, a_at / 4 + i) *
        @tensor.read_f32_at(b, b_at / 4 + i),
      )
    }
  }
}

///|
/// `dst = src * factor`.
fn scale_f32(
  dst : FixedArray[Byte],
  d_at : Int32,
  src : FixedArray[Byte],
  s_at : Int32,
  n : Int32,
  factor : Float,
  vector : Bool,
) -> Unit {
  if vector && n >= 4 {
    let v = @simd.f32x4_splat(factor)
    let mut i = 0
    while i + 4 <= n {
      @simd.v128_store(
        dst,
        d_at + i * 4,
        @simd.f32x4_mul(@simd.v128_load(src, s_at + i * 4), v),
      )
      i = i + 4
    }
    while i < n {
      @tensor.write_f32_at(
        dst,
        d_at / 4 + i,
        @tensor.read_f32_at(src, s_at / 4 + i) * factor,
      )
      i = i + 1
    }
  } else {
    for i in 0..<n {
      @tensor.write_f32_at(
        dst,
        d_at / 4 + i,
        @tensor.read_f32_at(src, s_at / 4 + i) * factor,
      )
    }
  }
}

///|
/// The sum of `n` floats, accumulated in double so a long row does not lose the
/// small terms.
fn sum_f32(
  image : FixedArray[Byte],
  at : Int32,
  n : Int32,
  vector : Bool,
) -> Double {
  if vector && n >= 4 {
    let mut acc = @simd.f32x4_splat(0.0F)
    let mut i = 0
    while i + 4 <= n {
      acc = @simd.f32x4_add(acc, @simd.v128_load(image, at + i * 4))
      i = i + 4
    }
    let mut sum = @simd.f32x4_extract_lane(acc, 0).to_double() +
      @simd.f32x4_extract_lane(acc, 1).to_double() +
      @simd.f32x4_extract_lane(acc, 2).to_double() +
      @simd.f32x4_extract_lane(acc, 3).to_double()
    while i < n {
      sum = sum + @tensor.read_f32_at(image, at / 4 + i).to_double()
      i = i + 1
    }
    sum
  } else {
    let mut sum = 0.0
    for i in 0..<n {
      sum = sum + @tensor.read_f32_at(image, at / 4 + i).to_double()
    }
    sum
  }
}

///|
/// The sum of the squares of `n` floats.
fn sum_sq_f32(
  image : FixedArray[Byte],
  at : Int32,
  n : Int32,
  vector : Bool,
) -> Double {
  if vector && n >= 4 {
    let mut acc = @simd.f32x4_splat(0.0F)
    let mut i = 0
    while i + 4 <= n {
      let v = @simd.v128_load(image, at + i * 4)
      acc = @simd.f32x4_add(acc, @simd.f32x4_mul(v, v))
      i = i + 4
    }
    let mut sum = @simd.f32x4_extract_lane(acc, 0).to_double() +
      @simd.f32x4_extract_lane(acc, 1).to_double() +
      @simd.f32x4_extract_lane(acc, 2).to_double() +
      @simd.f32x4_extract_lane(acc, 3).to_double()
    while i < n {
      let v = @tensor.read_f32_at(image, at / 4 + i).to_double()
      sum = sum + v * v
      i = i + 1
    }
    sum
  } else {
    let mut sum = 0.0
    for i in 0..<n {
      let v = @tensor.read_f32_at(image, at / 4 + i).to_double()
      sum = sum + v * v
    }
    sum
  }
}
