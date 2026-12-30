// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn write_u16_le(image : FixedArray[Byte], at : Int32, value : Int32) -> Unit {
  @slice.MutByteSlice::of(image).put_u16(
    at,
    value & 0xFFFF,
    order=@fixed.Little,
  ) catch {
    _ => ()
  }
}

///|
fn write_u32_le(image : FixedArray[Byte], at : Int32, value : UInt32) -> Unit {
  @slice.MutByteSlice::of(image).put_u32(at, value, order=@fixed.Little) catch {
    _ => ()
  }
}

///|
fn read_u16_le(image : FixedArray[Byte], at : Int32) -> Int32 {
  @slice.MutByteSlice::of(image).get_u16(at, order=@fixed.Little) catch {
    _ => 0
  }
}

///|
fn image_of(bytes : Array[Int32]) -> FixedArray[Byte] {
  let image = FixedArray::make(bytes.length(), b'\x00')
  for i, value in bytes {
    image[i] = value.to_byte()
  }
  image
}

///|
/// A block of Q4_0 with a known scale: every value packs the same nibble, so the
/// arithmetic can be checked by hand.
fn q4_0_block(
  scale_bits : Int32,
  low : Int32,
  high : Int32,
) -> FixedArray[Byte] {
  let image = FixedArray::make(18, b'\x00')
  write_u16_le(image, 0, scale_bits)
  for i in 0..<16 {
    @tensor.write_u8(image, 2 + i, low | (high << 4))
  }
  image
}

///|
test "Q4_0 unpacks a scale and two nibbles per byte" {
  // 1.0 as a half, with the low nibble 0 and the high nibble 15.
  let image = q4_0_block(0x3C00, 0, 15)
  let values = @quant.dequantize_row(dtype=@tensor.Q4_0, image~, n=32)
  assert_eq(values[0], -8.0F)
  assert_eq(values[15], -8.0F)
  assert_eq(values[16], 7.0F)
  assert_eq(values[31], 7.0F)
}

///|
test "Q4_1 unpacks a scale and a minimum" {
  let image = FixedArray::make(20, b'\x00')
  write_u16_le(image, 0, 0x3800) // 0.5
  write_u16_le(image, 2, 0x3C00) // 1.0
  for i in 0..<16 {
    @tensor.write_u8(image, 4 + i, 3 | (2 << 4))
  }
  let values = @quant.dequantize_row(dtype=@tensor.Q4_1, image~, n=32)
  assert_eq(values[0], 2.5F)
  assert_eq(values[16], 2.0F)
}

///|
test "Q5_0 reads the fifth bit from the map" {
  let image = FixedArray::make(22, b'\x00')
  write_u16_le(image, 0, 0x3C00) // 1.0
  // The low bit of the map lifts the first value by sixteen.
  write_u32_le(image, 2, 1U)
  let values = @quant.dequantize_row(dtype=@tensor.Q5_0, image~, n=32)
  assert_eq(values[0], 0.0F)
  assert_eq(values[1], -16.0F)
  assert_eq(values[16], -16.0F)
}

///|
test "Q8_0 multiplies each byte by the scale" {
  let image = FixedArray::make(34, b'\x00')
  write_u16_le(image, 0, 0x3800) // 0.5
  @tensor.write_u8(image, 2, 4)
  @tensor.write_u8(image, 3, 0xFE) // -2
  let values = @quant.dequantize_row(dtype=@tensor.Q8_0, image~, n=32)
  assert_eq(values[0], 2.0F)
  assert_eq(values[1], -1.0F)
  assert_eq(values[31], 0.0F)
}

///|
test "the writer and the reader agree within one step" {
  let values = Array::make(64, 0.0F)
  for i in 0..<64 {
    values[i] = Float::from_int(i - 32) / 37.0F
  }
  for dtype in [@tensor.Q8_0, @tensor.Q4_0] {
    let image = FixedArray::make(dtype.row_bytes(64), b'\x00')
    @quant.quantize_into(dtype~, values=values[:], image~)
    let back = @quant.dequantize_row(dtype~, image~, n=64)
    let step = if dtype == @tensor.Q8_0 { 1.0F / 127.0F } else { 1.0F / 8.0F }
    for i in 0..<64 {
      let error = (back[i] - values[i]).abs()
      assert_eq(error <= step + 1.0e-6F, true)
    }
  }
}

///|
test "a silent row writes a zero scale" {
  let image = FixedArray::make(34, b'\x00')
  @quant.quantize_into(
    dtype=@tensor.Q8_0,
    values=Array::make(32, 0.0F)[:],
    image~,
  )
  assert_eq(read_u16_le(image, 0), 0)
  for i in 0..<32 {
    assert_eq(@tensor.read_i8(image, 2 + i), 0)
  }
}

///|
test "a type without a writer is refused" {
  let image = FixedArray::make(22, b'\x00')
  let mut said = ""
  @quant.quantize_into(
    dtype=@tensor.Q5_0,
    values=Array::make(32, 0.0F)[:],
    image~,
  ) catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "no writer for Q5_0")
}

///|
test "a count that does not fill blocks is refused" {
  let image = image_of(Array::make(18, 0))
  let mut said = ""
  try {
    let _ = @quant.dequantize_row(dtype=@tensor.Q4_0, image~, n=31)
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "31 elements do not fill Q4_0 blocks of 32")
}

///|
test "an integer type has no floats to unpack" {
  let image = image_of(Array::make(8, 0))
  let mut said = ""
  try {
    let _ = @quant.dequantize_row(dtype=@tensor.I32, image~, n=2)
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "I32 holds whole numbers, not floats")
}

///|
test "a row unpacks through several blocks" {
  // Three Q4_0 blocks of the same shape: the third value of each block is the
  // third value of the row's block, not of the row.
  let image = FixedArray::make(54, b'\x00')
  for block in 0..<3 {
    write_u16_le(image, block * 18, 0x3C00)
    for i in 0..<16 {
      @tensor.write_u8(image, block * 18 + 2 + i, 8 | (8 << 4))
    }
  }
  let values = @quant.dequantize_row(dtype=@tensor.Q4_0, image~, n=96)
  for i in 0..<96 {
    assert_eq(values[i], 0.0F)
  }
}

///|
test "Q8_K roundtrip and IQ4_NL / IQ4_XS unpack exact table values" {
  let values = Array::make(256, 0.0F)
  for i in 0..<256 {
    values[i] = Float::from_int(i - 128) / 64.0F
  }
  let q8k_buf = FixedArray::make(@tensor.Q8_K.row_bytes(256), b'\x00')
  @quant.quantize_into(dtype=@tensor.Q8_K, values=values[:], image=q8k_buf)
  let q8k_back = @quant.dequantize_row(dtype=@tensor.Q8_K, image=q8k_buf, n=256)
  for i in 0..<256 {
    assert_eq((q8k_back[i] - values[i]).abs() <= 0.03F, true)
  }

  // IQ4_NL: scale=1.0 (0x3C00), low nibble=0 (-127), high nibble=15 (+113).
  let iq4nl = FixedArray::make(18, b'\x00')
  write_u16_le(iq4nl, 0, 0x3C00)
  for j in 0..<16 {
    @tensor.write_u8(iq4nl, 2 + j, 0 | (15 << 4))
  }
  let iq4nl_vals = @quant.dequantize_row(
    dtype=@tensor.IQ4_NL,
    image=iq4nl,
    n=32,
  )
  assert_eq(iq4nl_vals[0], -127.0F)
  assert_eq(iq4nl_vals[16], 113.0F)

  // IQ4_XS: d=1.0 (0x3C00), scales_h=0, scales_l=0 -> ls=0, dl=-32.0; nibble 8 -> +1 => -32.0.
  let iq4xs = FixedArray::make(136, b'\x00')
  write_u16_le(iq4xs, 0, 0x3C00)
  for j in 0..<128 {
    @tensor.write_u8(iq4xs, 8 + j, 8 | (8 << 4))
  }
  let iq4xs_vals = @quant.dequantize_row(
    dtype=@tensor.IQ4_XS,
    image=iq4xs,
    n=256,
  )
  assert_eq(iq4xs_vals[0], -32.0F)
  assert_eq(iq4xs_vals[255], -32.0F)
}
