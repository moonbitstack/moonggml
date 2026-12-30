// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn read_u16_le(image : FixedArray[Byte], at : Int32) -> Int32 {
  @slice.MutByteSlice::of(image).get_u16(at, order=@fixed.Little) catch {
    _ => 0
  }
}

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
fn read_u32_le(image : FixedArray[Byte], at : Int32) -> UInt32 {
  @slice.MutByteSlice::of(image).get_u32(at, order=@fixed.Little) catch {
    _ => 0U
  }
}

///|
fn write_u32_le(image : FixedArray[Byte], at : Int32, value : UInt32) -> Unit {
  @slice.MutByteSlice::of(image).put_u32(at, value, order=@fixed.Little) catch {
    _ => ()
  }
}

///|
fn read_f16(image : FixedArray[Byte], at : Int32) -> Float {
  let bits = read_u16_le(image, at)
  @fp.F16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
}

///|
fn f32_to_f16_bits(value : Float) -> Int32 {
  @fp.F16::of_f32(value).to_bits().reinterpret_as_int()
}

///|
fn bf16_to_f32(bits : Int32) -> Float {
  @fp.Bf16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
}

///|
fn f32_to_bf16_bits(value : Float) -> Int32 {
  @fp.Bf16::of_f32(value).to_bits().reinterpret_as_int()
}

///|
/// Writes the numbers of `n` elements, starting at byte `offset` of `image`,
/// into `dst` as floats starting at `dst_index`.
pub fn dequantize_into(
  dtype~ : @tensor.Dtype,
  image~ : FixedArray[Byte],
  offset~ : Int32 = 0,
  dst~ : FixedArray[Float],
  dst_index~ : Int32 = 0,
  n~ : Int32,
) -> Unit raise @tensor.Refused {
  let block = dtype.block_size()
  if n % block != 0 {
    raise @tensor.Refused(
      "\{n} elements do not fill \{dtype} blocks of \{block}",
    )
  }
  match dtype {
    @tensor.F32 =>
      for i in 0..<n {
        dst[dst_index + i] = @tensor.read_f32_at(image, offset / 4 + i)
      }
    @tensor.F16 =>
      for i in 0..<n {
        dst[dst_index + i] = read_f16(image, offset + i * 2)
      }
    @tensor.BF16 =>
      for i in 0..<n {
        dst[dst_index + i] = bf16_to_f32(read_u16_le(image, offset + i * 2))
      }
    @tensor.Q4_0 => dequantize_q4_0(image, offset, dst, dst_index, n)
    @tensor.Q4_1 => dequantize_q4_1(image, offset, dst, dst_index, n)
    @tensor.Q5_0 => dequantize_q5_0(image, offset, dst, dst_index, n)
    @tensor.Q5_1 => dequantize_q5_1(image, offset, dst, dst_index, n)
    @tensor.Q8_0 => dequantize_q8_0(image, offset, dst, dst_index, n)
    @tensor.Q2_K => dequantize_q2_k(image, offset, dst, dst_index, n)
    @tensor.Q3_K => dequantize_q3_k(image, offset, dst, dst_index, n)
    @tensor.Q4_K => dequantize_q4_k(image, offset, dst, dst_index, n)
    @tensor.Q5_K => dequantize_q5_k(image, offset, dst, dst_index, n)
    @tensor.Q6_K => dequantize_q6_k(image, offset, dst, dst_index, n)
    @tensor.Q8_K => dequantize_q8_k(image, offset, dst, dst_index, n)
    @tensor.IQ4_NL => dequantize_iq4_nl(image, offset, dst, dst_index, n)
    @tensor.IQ4_XS => dequantize_iq4_xs(image, offset, dst, dst_index, n)
    @tensor.TQ1_0 => dequantize_tq1_0(image, offset, dst, dst_index, n)
    @tensor.TQ2_0 => dequantize_tq2_0(image, offset, dst, dst_index, n)
    @tensor.MXFP4 => dequantize_mxfp4(image, offset, dst, dst_index, n)
    @tensor.MXFP8_E4M3 =>
      dequantize_mxfp8(image, offset, dst, dst_index, n, is_e5m2=false)
    @tensor.MXFP8_E5M2 =>
      dequantize_mxfp8(image, offset, dst, dst_index, n, is_e5m2=true)
    @tensor.F8_E4M3 =>
      for i in 0..<n {
        let b = @tensor.read_u8(image, offset + i)
        dst[dst_index + i] = @fp.F8E4M3::from_bits(b.reinterpret_as_uint()).to_f32()
      }
    @tensor.F8_E5M2 =>
      for i in 0..<n {
        let b = @tensor.read_u8(image, offset + i)
        dst[dst_index + i] = @fp.F8E5M2::from_bits(b.reinterpret_as_uint()).to_f32()
      }
    @tensor.I8 | @tensor.I16 | @tensor.I32 | @tensor.I64 | @tensor.UE8M0 =>
      raise @tensor.Refused("\{dtype} holds whole numbers, not floats")
    _ => raise @tensor.Refused("no dequantizer for \{dtype}")
  }
}

///|
/// The numbers of `n` elements read from byte `offset` of `image`.
pub fn dequantize_row(
  dtype~ : @tensor.Dtype,
  image~ : FixedArray[Byte],
  offset~ : Int32 = 0,
  n~ : Int32,
) -> Array[Float] raise @tensor.Refused {
  let dst = FixedArray::make(n, 0.0F)
  dequantize_into(dtype~, image~, offset~, dst~, n~)
  to_array(dst)
}

///|
/// Writes `values` into byte `offset` of `image` as `dtype`.
pub fn quantize_into(
  dtype~ : @tensor.Dtype,
  values~ : ArrayView[Float],
  image~ : FixedArray[Byte],
  offset~ : Int32 = 0,
) -> Unit raise @tensor.Refused {
  let n = values.length()
  let block = dtype.block_size()
  if n % block != 0 {
    raise @tensor.Refused(
      "\{n} elements do not fill \{dtype} blocks of \{block}",
    )
  }
  match dtype {
    @tensor.Q8_0 => quantize_q8_0(values, image, offset, n)
    @tensor.Q4_0 => quantize_q4_0(values, image, offset, n)
    @tensor.Q8_K => quantize_q8_k(values, image, offset, n)
    @tensor.TQ1_0 => quantize_tq1_0(values, image, offset)
    @tensor.TQ2_0 => quantize_tq2_0(values, image, offset)
    @tensor.MXFP4 => quantize_mxfp4(values, image, offset)
    @tensor.MXFP8_E4M3 => quantize_mxfp8(values, image, offset, is_e5m2=false)
    @tensor.MXFP8_E5M2 => quantize_mxfp8(values, image, offset, is_e5m2=true)
    @tensor.F32 =>
      for i in 0..<n {
        @tensor.write_f32_at(image, offset / 4 + i, values[i])
      }
    @tensor.F16 =>
      for i in 0..<n {
        write_u16_le(image, offset + i * 2, f32_to_f16_bits(values[i]))
      }
    @tensor.BF16 =>
      for i in 0..<n {
        write_u16_le(image, offset + i * 2, f32_to_bf16_bits(values[i]))
      }
    @tensor.F8_E4M3 =>
      for i in 0..<n {
        let bits = @fp.F8E4M3::of_f32(values[i]).to_bits().reinterpret_as_int()
        @tensor.write_u8(image, offset + i, bits)
      }
    @tensor.F8_E5M2 =>
      for i in 0..<n {
        let bits = @fp.F8E5M2::of_f32(values[i]).to_bits().reinterpret_as_int()
        @tensor.write_u8(image, offset + i, bits)
      }
    _ => raise @tensor.Refused("no writer for \{dtype}")
  }
}

///|
fn to_array(values : FixedArray[Float]) -> Array[Float] {
  let out = Array::make(values.length(), 0.0F)
  for i in 0..<values.length() {
    out[i] = values[i]
  }
  out
}

///|
/// Writes the numbers of `n` elements as floats into a byte image, starting at
/// element `dst_index`.
pub fn dequantize_into_image(
  dtype~ : @tensor.Dtype,
  image~ : FixedArray[Byte],
  offset~ : Int32 = 0,
  dst~ : FixedArray[Byte],
  dst_index~ : Int32 = 0,
  n~ : Int32,
) -> Unit raise @tensor.Refused {
  let scratch = FixedArray::make(n, 0.0F)
  dequantize_into(dtype~, image~, offset~, dst=scratch, n~)
  for i in 0..<n {
    @tensor.write_f32_at(dst, dst_index + i, scratch[i])
  }
}
