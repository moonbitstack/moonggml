// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Q8_K (256 elements, 292 bytes), IQ4_NL (32 elements, 18 bytes), and IQ4_XS
// (256 elements, 136 bytes) block codecs matching the GGUF specification.

///|
const QK_IQ4_NL : Int32 = 32

///|
let kvalues_iq4nl : FixedArray[Int32] = [
  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
]

///|
/// Q8_K: 4-byte f32 scale `d`, 256 signed bytes `qs`, 16 x i16 `bsums`.
fn dequantize_q8_k(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / QK_K) {
    let at = offset + block * 292
    let d = @tensor.read_f32_at(image, at / 4)
    let d_exact = if at % 4 == 0 {
      d
    } else {
      let bits = @tensor.read_u32_le(image, at).reinterpret_as_int()
      Float::reinterpret_from_int(bits)
    }
    let base = dst_index + block * QK_K
    for j in 0..<256 {
      dst[base + j] = Float::from_int(@tensor.read_i8(image, at + 4 + j)) *
        d_exact
    }
  }
}

///|
/// Writes Q8_K blocks: `f32 d` + `256 x i8 qs` + `16 x i16 bsums`.
fn quantize_q8_k(
  values : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / QK_K) {
    let base = block * QK_K
    let mut amax = 0.0F
    for j in 0..<256 {
      let a = values[base + j].abs()
      if a > amax {
        amax = a
      }
    }
    let d = amax / 127.0F
    let id = if d == 0.0F { 0.0F } else { 1.0F / d }
    let at = offset + block * 292
    @tensor.write_u32_le(
      image,
      at,
      d.reinterpret_as_int().reinterpret_as_uint(),
    )
    for g in 0..<16 {
      let mut bsum = 0
      for l in 0..<16 {
        let idx = g * 16 + l
        let q = round_half_away(values[base + idx] * id)
        let clamped = if q > 127 { 127 } else if q < -128 { -128 } else { q }
        @tensor.write_u8(image, at + 4 + idx, clamped & 0xFF)
        bsum = bsum + clamped
      }
      @tensor.write_u16_le(image, at + 260 + g * 2, bsum & 0xFFFF)
    }
  }
}

///|
/// IQ4_NL: 2-byte f16 scale `d` + 16 packed nibble bytes indexing `kvalues_iq4nl`.
fn dequantize_iq4_nl(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / QK_IQ4_NL) {
    let at = offset + block * 18
    let d = @tensor.read_f16(image, at)
    let base = dst_index + block * QK_IQ4_NL
    for j in 0..<16 {
      let byte = @tensor.read_u8(image, at + 2 + j)
      dst[base + j] = d * Float::from_int(kvalues_iq4nl[byte & 0x0F])
      dst[base + j + 16] = d * Float::from_int(kvalues_iq4nl[byte >> 4])
    }
  }
}

///|
/// IQ4_XS: f16 `d` (2B) + u16 `scales_h` (2B) + 4x u8 `scales_l` (4B) + 128x u8 `qs`.
fn dequantize_iq4_xs(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / QK_K) {
    let at = offset + block * 136
    let d = @tensor.read_f16(image, at)
    let scales_h = @tensor.read_u16_le(image, at + 2)
    let base = dst_index + block * QK_K
    for ib in 0..<8 {
      let sl = @tensor.read_u8(image, at + 4 + ib / 2)
      let ls = ((sl >> (4 * (ib % 2))) & 0x0F) |
        (((scales_h >> (2 * ib)) & 3) << 4)
      let dl = d * Float::from_int(ls - 32)
      let qs_base = at + 8 + ib * 16
      let out_base = base + ib * 32
      for j in 0..<16 {
        let byte = @tensor.read_u8(image, qs_base + j)
        dst[out_base + j] = dl * Float::from_int(kvalues_iq4nl[byte & 0x0F])
        dst[out_base + j + 16] = dl * Float::from_int(kvalues_iq4nl[byte >> 4])
      }
    }
  }
}

///|
/// Activation-importance (`imatrix`) weighted quantization for `Q4_0` and `Q8_0`:
/// chooses each block's scale to minimize `sum_i w_i * (x_i - dequant(q_i))^2`
/// rather than uniform abs-max scaling.
pub fn quantize_with_imatrix(
  dtype~ : @tensor.Dtype,
  values~ : ArrayView[Float],
  weights~ : ArrayView[Float],
  image~ : FixedArray[Byte],
  offset~ : Int32 = 0,
) -> Unit raise @tensor.Refused {
  let n = values.length()
  if weights.length() != n {
    raise @tensor.Refused(
      "imatrix weights length \{weights.length()} != values length \{n}",
    )
  }
  let block = dtype.block_size()
  if n % block != 0 {
    raise @tensor.Refused(
      "\{n} elements do not fill \{dtype} blocks of \{block}",
    )
  }
  match dtype {
    @tensor.Q4_0 => quantize_q4_0_imatrix(values, weights, image, offset, n)
    @tensor.Q8_0 => quantize_q8_0_imatrix(values, weights, image, offset, n)
    _ => raise @tensor.Refused("imatrix quantization supports Q4_0 and Q8_0")
  }
}

///|
fn quantize_q4_0_imatrix(
  values : ArrayView[Float],
  weights : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
  n : Int32,
) -> Unit {
  for blk in 0..<(n / QK) {
    let base = blk * QK
    let mut amax = 0.0F
    for j in 0..<QK {
      let a = values[base + j].abs()
      if a > amax {
        amax = a
      }
    }
    let mut best_d = amax / 7.5F
    let mut best_err = 1.0e30F
    // Search scale multipliers around abs-max using weighted MSE.
    for step in 0..<=24 {
      let factor = 0.5F + Float::from_int(step) * 0.04F
      let d = amax / 7.5F * factor
      if d == 0.0F {
        continue
      }
      let id = 1.0F / d
      let mut err = 0.0F
      for j in 0..<QK {
        let v = values[base + j]
        let q = round_half_away(v * id)
        let qc = if q < -8 { -8 } else if q > 7 { 7 } else { q }
        let diff = v - Float::from_int(qc) * d
        err = err + weights[base + j] * diff * diff
      }
      if err < best_err {
        best_err = err
        best_d = d
      }
    }
    let at = offset + blk * 18
    @tensor.write_u16_le(image, at, @tensor.f32_to_f16_bits(best_d))
    let id = if best_d == 0.0F { 0.0F } else { 1.0F / best_d }
    for j in 0..<16 {
      let q0 = round_half_away(values[base + j] * id)
      let q1 = round_half_away(values[base + j + 16] * id)
      let c0 = (if q0 < -8 { -8 } else if q0 > 7 { 7 } else { q0 }) + 8
      let c1 = (if q1 < -8 { -8 } else if q1 > 7 { 7 } else { q1 }) + 8
      @tensor.write_u8(image, at + 2 + j, c0 | (c1 << 4))
    }
  }
}

///|
fn quantize_q8_0_imatrix(
  values : ArrayView[Float],
  weights : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
  n : Int32,
) -> Unit {
  for blk in 0..<(n / QK) {
    let base = blk * QK
    let mut amax = 0.0F
    for j in 0..<QK {
      let a = values[base + j].abs()
      if a > amax {
        amax = a
      }
    }
    let mut best_d = amax / 127.0F
    let mut best_err = 1.0e30F
    for step in 0..<=20 {
      let factor = 0.6F + Float::from_int(step) * 0.03F
      let d = amax / 127.0F * factor
      if d == 0.0F {
        continue
      }
      let id = 1.0F / d
      let mut err = 0.0F
      for j in 0..<QK {
        let v = values[base + j]
        let q = round_half_away(v * id)
        let qc = if q < -127 { -127 } else if q > 127 { 127 } else { q }
        let diff = v - Float::from_int(qc) * d
        err = err + weights[base + j] * diff * diff
      }
      if err < best_err {
        best_err = err
        best_d = d
      }
    }
    let at = offset + blk * 34
    @tensor.write_u16_le(image, at, @tensor.f32_to_f16_bits(best_d))
    let id = if best_d == 0.0F { 0.0F } else { 1.0F / best_d }
    for j in 0..<QK {
      let q = round_half_away(values[base + j] * id)
      let qc = if q < -127 { -127 } else if q > 127 { 127 } else { q }
      @tensor.write_u8(image, at + 2 + j, qc & 0xFF)
    }
  }
}
