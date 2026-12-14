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
