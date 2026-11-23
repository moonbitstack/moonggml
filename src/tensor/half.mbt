// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Half precision, both of them: the 16-bit float the quantised blocks keep
// their scale in, and the truncated 32-bit float some model files carry.
// Conversions are bit exact and round to nearest even, so a value that travels
// through 16 bits and back is the value the file meant.

///|
/// The number a 16-bit float pattern stands for.
pub fn f16_to_f32(bits : Int32) -> Float {
  let b = bits.reinterpret_as_uint() & 0xFFFFU
  let sign = (b & 0x8000U) << 16
  let exponent = (b >> 10) & 0x1FU
  let mantissa = b & 0x3FFU
  let out = if exponent == 0 {
    if mantissa == 0 {
      sign
    } else {
      let mut exponent = 113
      let mut mantissa = mantissa
      while (mantissa & 0x400U) == 0U {
        mantissa = mantissa << 1
        exponent = exponent - 1
      }
      sign |
      (exponent.reinterpret_as_uint() << 23) |
      ((mantissa & 0x3FFU) << 13)
    }
  } else if exponent == 0x1FU {
    sign | 0x7F800000U | (mantissa << 13)
  } else {
    sign | ((exponent + 112U) << 23) | (mantissa << 13)
  }
  Float::reinterpret_from_int(out.reinterpret_as_int())
}

///|
/// The 16-bit pattern nearest to `value`, ties to even.
///
/// Values beyond the range of the format become infinities, and values below it
/// become subnormals down to 2^-24 before flushing to zero, which is what the
/// hardware and the reference implementation do.
pub fn f32_to_f16_bits(value : Float) -> Int32 {
  let b = value.reinterpret_as_int().reinterpret_as_uint()
  let sign = (b >> 16) & 0x8000U
  let exponent = ((b >> 23) & 0xFFU).reinterpret_as_int()
  let mantissa = b & 0x7FFFFFU
  if exponent == 0xFF {
    let tail = if mantissa == 0 { 0U } else { 0x200U | (mantissa >> 13) }
    return (sign | 0x7C00U | tail).reinterpret_as_int()
  }
  let e = exponent - 127 + 15
  if e >= 0x1F {
    return (sign | 0x7C00U).reinterpret_as_int()
  }
  if e <= 0 {
    if e < -10 {
      return sign.reinterpret_as_int()
    }
    let mantissa = mantissa | 0x800000U
    let shift = 14 - e
    let mut half = mantissa >> shift
    let rest = mantissa & ((1U << shift) - 1U)
    let halfway = 1U << (shift - 1)
    if rest > halfway || (rest == halfway && (half & 1U) == 1U) {
      half = half + 1U
    }
    return (sign | half).reinterpret_as_int()
  }
  let mut half = mantissa >> 13
  let rest = mantissa & 0x1FFFU
  if rest > 0x1000U || (rest == 0x1000U && (half & 1U) == 1U) {
    half = half + 1U
    if half == 0x400U {
      half = 0U
      let e = e + 1
      if e >= 0x1F {
        return (sign | 0x7C00U).reinterpret_as_int()
      }
      return (sign | (e.reinterpret_as_uint() << 10) | half).reinterpret_as_int()
    }
  }
  (sign | (e.reinterpret_as_uint() << 10) | half).reinterpret_as_int()
}

///|
/// The number a truncated 32-bit float pattern stands for.
pub fn bf16_to_f32(bits : Int32) -> Float {
  Float::reinterpret_from_int(
    (bits.reinterpret_as_uint() << 16).reinterpret_as_int(),
  )
}

///|
/// The truncated pattern nearest to `value`, ties to even.
pub fn f32_to_bf16_bits(value : Float) -> Int32 {
  let b = value.reinterpret_as_int().reinterpret_as_uint()
  let rest = b & 0xFFFFU
  let mut high = b >> 16
  if rest > 0x8000U || (rest == 0x8000U && (high & 1U) == 1U) {
    high = high + 1U
  }
  high.reinterpret_as_int()
}
