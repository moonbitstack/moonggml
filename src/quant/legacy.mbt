// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// The five formats of the first generation: 32 elements in a block, a 16-bit
// scale, and either a half byte or a byte per element.

///|
/// The block of Q4_0: a scale, then 32 four-bit values packed two to a byte,
/// the first sixteen in the low half of each byte.
fn dequantize_q4_0(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / 32) {
    let at = offset + block * 18
    let d = @tensor.read_f16(image, at)
    for j in 0..<16 {
      let byte = @tensor.read_u8(image, at + 2 + j)
      dst[dst_index + block * 32 + j] = Float::from_int((byte & 0x0F) - 8) * d
      dst[dst_index + block * 32 + j + 16] = Float::from_int((byte >> 4) - 8) *
        d
    }
  }
}

///|
/// The block of Q4_1: a scale and an offset, then 32 four-bit values.
fn dequantize_q4_1(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / 32) {
    let at = offset + block * 20
    let d = @tensor.read_f16(image, at)
    let m = @tensor.read_f16(image, at + 2)
    for j in 0..<16 {
      let byte = @tensor.read_u8(image, at + 4 + j)
      dst[dst_index + block * 32 + j] = Float::from_int(byte & 0x0F) * d + m
      dst[dst_index + block * 32 + j + 16] = Float::from_int(byte >> 4) * d + m
    }
  }
}

///|
/// The block of Q5_0: a scale, a 32-bit map of fifth bits, then 32 four-bit
/// values. The fifth bit is what makes the value signed around -16.
fn dequantize_q5_0(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / 32) {
    let at = offset + block * 22
    let d = @tensor.read_f16(image, at)
    let high = @tensor.read_u32_le(image, at + 2)
    for j in 0..<16 {
      let byte = @tensor.read_u8(image, at + 6 + j)
      let xh_0 = (high >> j << 4) & 0x10U
      let xh_1 = (high >> (j + 12)) & 0x10U
      let x0 = ((byte & 0x0F).reinterpret_as_uint() | xh_0).reinterpret_as_int() -
        16
      let x1 = ((byte >> 4).reinterpret_as_uint() | xh_1).reinterpret_as_int() -
        16
      dst[dst_index + block * 32 + j] = Float::from_int(x0) * d
      dst[dst_index + block * 32 + j + 16] = Float::from_int(x1) * d
    }
  }
}

///|
/// The block of Q5_1: a scale, an offset, a 32-bit map of fifth bits, then 32
/// four-bit values.
fn dequantize_q5_1(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / 32) {
    let at = offset + block * 24
    let d = @tensor.read_f16(image, at)
    let m = @tensor.read_f16(image, at + 2)
    let high = @tensor.read_u32_le(image, at + 4)
    for j in 0..<16 {
      let byte = @tensor.read_u8(image, at + 8 + j)
      let xh_0 = (high >> j << 4) & 0x10U
      let xh_1 = (high >> (j + 12)) & 0x10U
      let x0 = ((byte & 0x0F).reinterpret_as_uint() | xh_0).reinterpret_as_int()
      let x1 = ((byte >> 4).reinterpret_as_uint() | xh_1).reinterpret_as_int()
      dst[dst_index + block * 32 + j] = Float::from_int(x0) * d + m
      dst[dst_index + block * 32 + j + 16] = Float::from_int(x1) * d + m
    }
  }
}

///|
/// The block of Q8_0: a scale and 32 signed bytes.
fn dequantize_q8_0(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / 32) {
    let at = offset + block * 34
    let d = @tensor.read_f16(image, at)
    for j in 0..<32 {
      dst[dst_index + block * 32 + j] = Float::from_int(
          @tensor.read_i8(image, at + 2 + j),
        ) *
        d
    }
  }
}

///|
/// Writes Q4_0 blocks: the scale is the largest magnitude over -8, so the
/// values are scaled to fill four bits, and a value is stored as its distance
/// from 8 in halves of a step.
fn quantize_q4_0(
  values : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / 32) {
    let base = block * 32
    let mut amax = 0.0F
    let mut max = 0.0F
    for j in 0..<32 {
      let v = values[base + j]
      let a = v.abs()
      if amax < a {
        amax = a
        max = v
      }
    }
    let d = max / -8.0F
    let id = if d == 0.0F { 0.0F } else { 1.0F / d }
    let at = offset + block * 18
    @tensor.write_u16_le(image, at, @tensor.f32_to_f16_bits(d))
    for j in 0..<16 {
      let x0 = values[base + j] * id + 8.5F
      let x1 = values[base + j + 16] * id + 8.5F
      let xi0 = smallest(15, x0.to_int64().to_int())
      let xi1 = smallest(15, x1.to_int64().to_int())
      @tensor.write_u8(image, at + 2 + j, xi0 | (xi1 << 4))
    }
  }
}

///|
/// Writes Q8_0 blocks: the scale is the largest magnitude over 127, and each
/// value is rounded to the nearest whole step, ties away from zero.
fn quantize_q8_0(
  values : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / 32) {
    let base = block * 32
    let mut amax = 0.0F
    for j in 0..<32 {
      let a = values[base + j].abs()
      if amax < a {
        amax = a
      }
    }
    let d = amax / 127.0F
    let id = if d == 0.0F { 0.0F } else { 1.0F / d }
    let at = offset + block * 34
    @tensor.write_u16_le(image, at, @tensor.f32_to_f16_bits(d))
    for j in 0..<32 {
      let xi = round_half_away(values[base + j] * id)
      @tensor.write_u8(image, at + 2 + j, xi & 0xFF)
    }
  }
}

///|
fn smallest(a : Int32, b : Int32) -> Int32 {
  if a < b {
    a
  } else {
    b
  }
}

///|
/// The nearest whole number, ties away from zero: what the C library's `roundf`
/// does and what the reference implementation's writer relies on.
fn round_half_away(x : Float) -> Int32 {
  if x >= 0.0F {
    (x + 0.5F).to_int64().to_int()
  } else {
    -(-x + 0.5F).to_int64().to_int()
  }
}
