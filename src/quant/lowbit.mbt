// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Frontier low-bit and microscaling codecs: 1.58-bit ternary `TQ1_0`/`TQ2_0`,
// `FP8` (`E4M3`/`E5M2`), and microscaling `MXFP4` (E2M1 with E8M0 shared scale).

///|
/// Ternary block size for `TQ1_0` and `TQ2_0`.
pub const QK_TQ : Int32 = 256

///|
/// Microscaling FP4 block size (32 elements share one E8M0 exponent byte).
pub const QK_MXFP4 : Int32 = 32

///|
/// Magnitude lookup table for IEEE/OCP E2M1 FP4 nibbles (index `0..7`).
let kvalues_mxfp4 : FixedArray[Float] = [
  0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
]

///|
/// Decodes an E8M0 power-of-two shared exponent byte (`2^(exp - 127)`).
pub fn e8m0_to_f32(exp : Int32) -> Float {
  let e = exp & 0xFF
  if e == 0 {
    Float::from_double(5.877471754111438e-39)
  } else {
    Float::reinterpret_from_int(e << 23)
  }
}

///|
/// Encodes a positive scale into the nearest E8M0 exponent byte (`0..254`).
pub fn f32_to_e8m0(scale : Float) -> Int32 {
  if scale <= 0.0F {
    return 0
  }
  let bits = scale.reinterpret_as_int()
  let exp = (bits >> 23) & 0xFF
  let mant = bits & 0x7FFFFF
  let rounded = if mant > 0 && exp < 254 { exp + 1 } else { exp }
  if rounded < 0 {
    0
  } else if rounded > 254 {
    254
  } else {
    rounded
  }
}

///|
/// Dequantizes a `TQ2_0` block (64 packed 2-bit trits + 2-byte F16 scale).
pub fn dequantize_tq2_0(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit raise @tensor.Refused {
  if n % QK_TQ != 0 {
    raise @tensor.Refused("TQ2_0 requires multiples of \{QK_TQ}, got \{n}")
  }
  for block in 0..<(n / QK_TQ) {
    let at = offset + block * 66
    let d = @tensor.read_f16(image, at + 64)
    let base = dst_index + block * QK_TQ
    for j in 0..<64 {
      let byte = @tensor.read_u8(image, at + j)
      for s in 0..<4 {
        let q = ((byte >> (s * 2)) & 3) - 1
        dst[base + s * 64 + j] = Float::from_int(q) * d
      }
    }
  }
}

///|
/// Quantizes `values` into `TQ2_0` ternary blocks (`{-1, 0, +1}` with F16 scale).
pub fn quantize_tq2_0(
  values : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
) -> Unit raise @tensor.Refused {
  let n = values.length()
  if n % QK_TQ != 0 {
    raise @tensor.Refused("TQ2_0 requires multiples of \{QK_TQ}, got \{n}")
  }
  for block in 0..<(n / QK_TQ) {
    let base = block * QK_TQ
    let mut sum_abs = 0.0F
    for j in 0..<QK_TQ {
      sum_abs = sum_abs + values[base + j].abs()
    }
    let scale = sum_abs / Float::from_int(QK_TQ)
    let thresh = scale * 0.5F
    let at = offset + block * 66
    for j in 0..<64 {
      let mut packed = 0
      for s in 0..<4 {
        let v = values[base + s * 64 + j]
        let trit = if v > thresh { 2 } else if v < -thresh { 0 } else { 1 }
        packed = packed | (trit << (s * 2))
      }
      @tensor.write_u8(image, at + j, packed)
    }
    @tensor.write_u16_le(image, at + 64, @tensor.f32_to_f16_bits(scale))
  }
}

///|
/// Dequantizes a `TQ1_0` block (48 base-3 bytes + 4 tail bytes + 2-byte F16 scale).
pub fn dequantize_tq1_0(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit raise @tensor.Refused {
  if n % QK_TQ != 0 {
    raise @tensor.Refused("TQ1_0 requires multiples of \{QK_TQ}, got \{n}")
  }
  for block in 0..<(n / QK_TQ) {
    let at = offset + block * 54
    let d = @tensor.read_f16(image, at + 52)
    let base = dst_index + block * QK_TQ
    for j in 0..<48 {
      let mut q = @tensor.read_u8(image, at + j)
      for s in 0..<5 {
        let xi = ((q * 3) >> 8) - 1
        q = (q * 3) & 0xFF
        dst[base + s * 48 + j] = Float::from_int(xi) * d
      }
    }
    for j in 0..<4 {
      let mut q = @tensor.read_u8(image, at + 48 + j)
      for s in 0..<4 {
        let xi = ((q * 3) >> 8) - 1
        q = (q * 3) & 0xFF
        dst[base + 240 + s * 4 + j] = Float::from_int(xi) * d
      }
    }
  }
}

///|
/// Decodes an OCP FP8 E4M3FN byte into `Float` (no infinity; `0x7F`/`0xFF` are NaN).
pub fn f8_e4m3_to_f32(byte : Int32) -> Float {
  let b = byte & 0xFF
  let sign = if (b & 0x80) != 0 { -1.0F } else { 1.0F }
  let exp = (b >> 3) & 0x0F
  let mant = b & 0x07
  if exp == 0 {
    sign * Float::from_int(mant) * 0.001953125F
  } else if exp == 15 && mant == 7 {
    0.0F / 0.0F
  } else {
    let scale = pow2_f32(exp - 7)
    sign * (1.0F + Float::from_int(mant) * 0.125F) * scale
  }
}

///|
/// Encodes a `Float` to the nearest OCP FP8 E4M3FN byte (clamped to ±448).
pub fn f32_to_f8_e4m3(value : Float) -> Int32 {
  if value.is_nan() {
    return 0x7F
  }
  let sign = if value < 0.0F { 0x80 } else { 0 }
  let ax = value.abs()
  if ax == 0.0F {
    return sign
  }
  let clamped = if ax > 448.0F { 448.0F } else { ax }
  let mut best = 0
  let mut best_err = 1.0e30F
  for cand in 0..<127 {
    let err = (f8_e4m3_to_f32(cand) - clamped).abs()
    if err < best_err {
      best_err = err
      best = cand
    }
  }
  sign | best
}

///|
/// Decodes an IEEE-like FP8 E5M2 byte into `Float`.
pub fn f8_e5m2_to_f32(byte : Int32) -> Float {
  let b = byte & 0xFF
  let sign = if (b & 0x80) != 0 { -1.0F } else { 1.0F }
  let exp = (b >> 2) & 0x1F
  let mant = b & 0x03
  if exp == 0 {
    sign * Float::from_int(mant) * pow2_f32(-16)
  } else if exp == 31 {
    if mant == 0 {
      sign * (1.0F / 0.0F)
    } else {
      0.0F / 0.0F
    }
  } else {
    sign * (1.0F + Float::from_int(mant) * 0.25F) * pow2_f32(exp - 15)
  }
}

///|
/// Encodes a `Float` to the nearest FP8 E5M2 byte (clamped to ±57344).
pub fn f32_to_f8_e5m2(value : Float) -> Int32 {
  if value.is_nan() {
    return 0x7F
  }
  let sign = if value < 0.0F { 0x80 } else { 0 }
  let ax = value.abs()
  if ax == 0.0F {
    return sign
  }
  let clamped = if ax > 57344.0F { 57344.0F } else { ax }
  let mut best = 0
  let mut best_err = 1.0e30F
  for cand in 0..<124 {
    let err = (f8_e5m2_to_f32(cand) - clamped).abs()
    if err < best_err {
      best_err = err
      best = cand
    }
  }
  sign | best
}

///|
fn pow2_f32(exp : Int32) -> Float {
  let mut acc = 1.0F
  if exp >= 0 {
    for _ in 0..<exp {
      acc = acc * 2.0F
    }
  } else {
    for _ in 0..<-exp {
      acc = acc * 0.5F
    }
  }
  acc
}

///|
/// Dequantizes `MXFP4` blocks (1-byte E8M0 shared exponent + 16 packed E2M1 bytes).
pub fn dequantize_mxfp4(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit raise @tensor.Refused {
  if n % QK_MXFP4 != 0 {
    raise @tensor.Refused("MXFP4 requires multiples of \{QK_MXFP4}, got \{n}")
  }
  for block in 0..<(n / QK_MXFP4) {
    let at = offset + block * 17
    let scale = e8m0_to_f32(@tensor.read_u8(image, at))
    let base = dst_index + block * QK_MXFP4
    for j in 0..<16 {
      let byte = @tensor.read_u8(image, at + 1 + j)
      let lo = byte & 0x0F
      let hi = (byte >> 4) & 0x0F
      let s_lo = if (lo & 8) != 0 { -1.0F } else { 1.0F }
      let s_hi = if (hi & 8) != 0 { -1.0F } else { 1.0F }
      dst[base + j] = s_lo * kvalues_mxfp4[lo & 7] * scale
      dst[base + j + 16] = s_hi * kvalues_mxfp4[hi & 7] * scale
    }
  }
}

///|
/// Quantizes `values` into `MXFP4` blocks using E8M0 shared exponents and E2M1 codes.
pub fn quantize_mxfp4(
  values : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
) -> Unit raise @tensor.Refused {
  let n = values.length()
  if n % QK_MXFP4 != 0 {
    raise @tensor.Refused("MXFP4 requires multiples of \{QK_MXFP4}, got \{n}")
  }
  for block in 0..<(n / QK_MXFP4) {
    let base = block * QK_MXFP4
    let mut amax = 0.0F
    for j in 0..<QK_MXFP4 {
      let a = values[base + j].abs()
      if a > amax {
        amax = a
      }
    }
    let exp = f32_to_e8m0(amax / 6.0F)
    let scale = e8m0_to_f32(exp)
    let inv = if scale == 0.0F { 0.0F } else { 1.0F / scale }
    let at = offset + block * 17
    @tensor.write_u8(image, at, exp)
    for j in 0..<16 {
      let q_lo = encode_e2m1(values[base + j] * inv)
      let q_hi = encode_e2m1(values[base + j + 16] * inv)
      @tensor.write_u8(image, at + 1 + j, q_lo | (q_hi << 4))
    }
  }
}

///|
fn encode_e2m1(v : Float) -> Int32 {
  let sign = if v < 0.0F { 8 } else { 0 }
  let ax = v.abs()
  let mut best = 0
  let mut best_err = 1.0e30F
  for i in 0..<8 {
    let err = (kvalues_mxfp4[i] - ax).abs()
    if err < best_err {
      best_err = err
      best = i
    }
  }
  sign | best
}
