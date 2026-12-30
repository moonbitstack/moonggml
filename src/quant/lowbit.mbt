// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Frontier low-bit and microscaling codecs: 1.58-bit ternary `TQ1_0`/`TQ2_0`,
// and OCP microscaling `MXFP4`/`MXFP8`, delegating scalar encodings (`Ue8m0`,
// `F8E4M3`, `F8E5M2`, `Fp4E2M1`, `F16`) to `@moonnum/fp` (D15).

///|
/// Ternary block size for `TQ1_0` and `TQ2_0`.
pub const QK_TQ : Int32 = 256

///|
/// Microscaling block size (32 elements share one `Ue8m0` exponent byte).
pub const QK_MX : Int32 = 32

///|
/// Microscaling FP4 block size (32 elements share one `Ue8m0` exponent byte).
pub const QK_MXFP4 : Int32 = 32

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
    let d = read_f16(image, at + 64)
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
    write_u16_le(image, at + 64, f32_to_f16_bits(scale))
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
    let d = read_f16(image, at + 52)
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
/// Packs 5 base-3 trits (each in `0..2`, representing `-1..+1`) into a byte
/// compatible with `dequantize_tq1_0`'s fixed-point `(q * 3) >> 8` extraction.
fn pack_trits5(
  t0 : Int32,
  t1 : Int32,
  t2 : Int32,
  t3 : Int32,
  t4 : Int32,
) -> Int32 {
  let code = t0 * 81 + t1 * 27 + t2 * 9 + t3 * 3 + t4
  (code * 256 + 242) / 243
}

///|
/// Packs 4 base-3 trits (each in `0..2`) into a tail byte for `TQ1_0`.
fn pack_trits4(t0 : Int32, t1 : Int32, t2 : Int32, t3 : Int32) -> Int32 {
  let code = t0 * 27 + t1 * 9 + t2 * 3 + t3
  (code * 256 + 80) / 81
}

///|
/// Quantizes `values` into `TQ1_0` base-3 ternary blocks (`54` bytes / `256` elems).
pub fn quantize_tq1_0(
  values : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
) -> Unit raise @tensor.Refused {
  let n = values.length()
  if n % QK_TQ != 0 {
    raise @tensor.Refused("TQ1_0 requires multiples of \{QK_TQ}, got \{n}")
  }
  for block in 0..<(n / QK_TQ) {
    let base = block * QK_TQ
    let mut sum_abs = 0.0F
    for j in 0..<QK_TQ {
      sum_abs = sum_abs + values[base + j].abs()
    }
    let scale = sum_abs / Float::from_int(QK_TQ)
    let thresh = scale * 0.5F
    let at = offset + block * 54
    let trit = fn(v : Float) -> Int32 {
      if v > thresh {
        2
      } else if v < -thresh {
        0
      } else {
        1
      }
    }
    for j in 0..<48 {
      let b = pack_trits5(
        trit(values[base + j]),
        trit(values[base + 48 + j]),
        trit(values[base + 96 + j]),
        trit(values[base + 144 + j]),
        trit(values[base + 192 + j]),
      )
      @tensor.write_u8(image, at + j, b)
    }
    for j in 0..<4 {
      let b = pack_trits4(
        trit(values[base + 240 + j]),
        trit(values[base + 244 + j]),
        trit(values[base + 248 + j]),
        trit(values[base + 252 + j]),
      )
      @tensor.write_u8(image, at + 48 + j, b)
    }
    write_u16_le(image, at + 52, f32_to_f16_bits(scale))
  }
}

///|
/// Dequantizes `MXFP4` blocks (1-byte `Ue8m0` shared exponent + 16 packed E2M1 bytes).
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
    let scale = @fp.Ue8m0::from_bits(
      @tensor.read_u8(image, at).reinterpret_as_uint(),
    ).to_f32()
    let base = dst_index + block * QK_MXFP4
    for j in 0..<16 {
      let (lo, hi) = @fp.Fp4E2M1::unpack_pair(image[at + 1 + j])
      dst[base + j] = lo.to_f32() * scale
      dst[base + j + 16] = hi.to_f32() * scale
    }
  }
}

///|
/// Quantizes `values` into `MXFP4` blocks using `@fp.Ue8m0` and `@fp.Fp4E2M1`.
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
    let mut exp = @fp.Ue8m0::of_f32(amax / 6.0F)
    if amax > 0.0F && exp.to_f32() * 6.0F < amax && exp.to_bits() < 254U {
      exp = @fp.Ue8m0::from_bits(exp.to_bits() + 1U)
    }
    let scale = exp.to_f32()
    let inv = if scale == 0.0F { 0.0F } else { 1.0F / scale }
    let at = offset + block * 17
    @tensor.write_u8(image, at, exp.to_bits().reinterpret_as_int())
    for j in 0..<16 {
      let q_lo = @fp.Fp4E2M1::of_f32(values[base + j] * inv)
      let q_hi = @fp.Fp4E2M1::of_f32(values[base + j + 16] * inv)
      image[at + 1 + j] = @fp.Fp4E2M1::pack_pair(q_lo, q_hi)
    }
  }
}

///|
/// Dequantizes `MXFP8` (`E4M3` or `E5M2`) blocks via `@fp.Ue8m0` and `@fp.F8*`.
pub fn dequantize_mxfp8(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
  is_e5m2~ : Bool = false,
) -> Unit raise @tensor.Refused {
  if n % QK_MX != 0 {
    raise @tensor.Refused("MXFP8 requires multiples of \{QK_MX}, got \{n}")
  }
  for block in 0..<(n / QK_MX) {
    let at = offset + block * 33
    let scale = @fp.Ue8m0::from_bits(
      @tensor.read_u8(image, at).reinterpret_as_uint(),
    ).to_f32()
    let base = dst_index + block * QK_MX
    for j in 0..<QK_MX {
      let b = @tensor.read_u8(image, at + 1 + j).reinterpret_as_uint()
      let elem = if is_e5m2 {
        @fp.F8E5M2::from_bits(b).to_f32()
      } else {
        @fp.F8E4M3::from_bits(b).to_f32()
      }
      dst[base + j] = elem * scale
    }
  }
}

///|
/// Quantizes `values` into `MXFP8` (`E4M3` or `E5M2`) blocks.
pub fn quantize_mxfp8(
  values : ArrayView[Float],
  image : FixedArray[Byte],
  offset : Int32,
  is_e5m2~ : Bool = false,
) -> Unit raise @tensor.Refused {
  let n = values.length()
  if n % QK_MX != 0 {
    raise @tensor.Refused("MXFP8 requires multiples of \{QK_MX}, got \{n}")
  }
  let max_rep = if is_e5m2 { 57344.0F } else { 448.0F }
  for block in 0..<(n / QK_MX) {
    let base = block * QK_MX
    let mut amax = 0.0F
    for j in 0..<QK_MX {
      let a = values[base + j].abs()
      if a > amax {
        amax = a
      }
    }
    let mut exp = if amax == 0.0F {
      @fp.Ue8m0::from_bits(127U)
    } else {
      @fp.Ue8m0::of_f32(amax / max_rep)
    }
    if amax > 0.0F && exp.to_f32() * max_rep < amax && exp.to_bits() < 254U {
      exp = @fp.Ue8m0::from_bits(exp.to_bits() + 1U)
    }
    let scale = exp.to_f32()
    let inv = if scale == 0.0F { 0.0F } else { 1.0F / scale }
    let at = offset + block * 33
    @tensor.write_u8(image, at, exp.to_bits().reinterpret_as_int())
    for j in 0..<QK_MX {
      let bits = if is_e5m2 {
        @fp.F8E5M2::of_f32(values[base + j] * inv).to_bits()
      } else {
        @fp.F8E4M3::of_f32(values[base + j] * inv).to_bits()
      }
      @tensor.write_u8(image, at + 1 + j, bits.reinterpret_as_int())
    }
  }
}
