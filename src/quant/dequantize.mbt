// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Writes the numbers of `n` elements, starting at byte `offset` of `image`,
/// into `dst` as floats starting at `dst_index`.
///
/// The blocks are read in the order the format stores them, so a row of Q4_0
/// values comes out interleaved across the two halves of each block, which is
/// the order every kernel downstream expects.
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
        dst[dst_index + i] = @tensor.read_f16(image, offset + i * 2)
      }
    @tensor.BF16 =>
      for i in 0..<n {
        dst[dst_index + i] = @tensor.bf16_to_f32(
          @tensor.read_u16_le(image, offset + i * 2),
        )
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
    @tensor.I32 => raise @tensor.Refused("I32 holds whole numbers, not floats")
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
///
/// Only Q8_0 and Q4_0 have a writer: those are the two a caller has to produce
/// to build a quantised tensor from scratch. The other layouts are read only,
/// because they come from a file that was written elsewhere.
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
    @tensor.F32 =>
      for i in 0..<n {
        @tensor.write_f32_at(image, offset / 4 + i, values[i])
      }
    @tensor.F16 =>
      for i in 0..<n {
        @tensor.write_u16_le(
          image,
          offset + i * 2,
          @tensor.f32_to_f16_bits(values[i]),
        )
      }
    @tensor.BF16 =>
      for i in 0..<n {
        @tensor.write_u16_le(
          image,
          offset + i * 2,
          @tensor.f32_to_bf16_bits(values[i]),
        )
      }
    _ =>
      raise @tensor.Refused(
        "no writer for \{dtype}; only Q8_0 and Q4_0 have one",
      )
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
/// element `dst_index`. A kernel that keeps a row of floats in an image uses
/// this to unpack a row of blocks into it.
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
