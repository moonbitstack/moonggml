// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// BitNet b1.58 (T-MAC style) multiplication-free ternary LUT dot product.
// Precomputes 3^4 = 81 partial sums per 4-activation group so inner loops
// perform pure table lookups and additions with zero floating-point multiplies
// per weight element.

///|
/// Builds a 4-element ternary lookup table (`81` entries per group) for an
/// activation vector `act` whose length is a multiple of `4`.
pub fn build_ternary_lut(
  act : ArrayView[Float],
) -> Array[Float] raise @tensor.Refused {
  let n = act.length()
  if n % 4 != 0 {
    raise @tensor.Refused(
      "ternary LUT length must be a multiple of 4, got \{n}",
    )
  }
  let groups = n / 4
  let lut = Array::make(groups * 81, 0.0F)
  for g in 0..<groups {
    let a0 = act[g * 4]
    let a1 = act[g * 4 + 1]
    let a2 = act[g * 4 + 2]
    let a3 = act[g * 4 + 3]
    let base = g * 81
    let mut idx = 0
    for t0 in 0..<3 {
      let s0 = Float::from_int(t0 - 1) * a0
      for t1 in 0..<3 {
        let s1 = s0 + Float::from_int(t1 - 1) * a1
        for t2 in 0..<3 {
          let s2 = s1 + Float::from_int(t2 - 1) * a2
          for t3 in 0..<3 {
            lut[base + idx] = s2 + Float::from_int(t3 - 1) * a3
            idx = idx + 1
          }
        }
      }
    }
  }
  lut
}

///|
/// Computes `dot(tq2_0_row, act)` using a precomputed `build_ternary_lut(act)`
/// table with zero floating-point multiplications in the inner trit loop.
pub fn vec_dot_tq2_0_lut(
  weights : FixedArray[Byte],
  offset : Int32,
  lut : ArrayView[Float],
  n : Int32,
) -> Float raise @tensor.Refused {
  if n % QK_TQ != 0 {
    raise @tensor.Refused("TQ2_0 LUT requires multiples of \{QK_TQ}, got \{n}")
  }
  let groups = n / 4
  if lut.length() < groups * 81 {
    raise @tensor.Refused("ternary LUT buffer too small for \{n} elements")
  }
  let mut total = 0.0F
  for block in 0..<(n / QK_TQ) {
    let at = offset + block * 66
    let d = read_f16(weights, at + 64)
    let g_base = block * 64
    let mut block_acc = 0.0F
    for s in 0..<4 {
      let shift = s * 2
      for j in 0..<16 {
        let b0 = (@tensor.read_u8(weights, at + j * 4) >> shift) & 3
        let b1 = (@tensor.read_u8(weights, at + j * 4 + 1) >> shift) & 3
        let b2 = (@tensor.read_u8(weights, at + j * 4 + 2) >> shift) & 3
        let b3 = (@tensor.read_u8(weights, at + j * 4 + 3) >> shift) & 3
        let code = b0 * 27 + b1 * 9 + b2 * 3 + b3
        let g = g_base + s * 16 + j
        block_acc = block_acc + lut[g * 81 + code]
      }
    }
    total = total + block_acc * d
  }
  total
}

///|
/// Computes `dot(tq1_0_row, act)` directly over base-3 packed `TQ1_0` bytes
/// using addition/subtraction accumulation (no per-weight FP multiply).
pub fn vec_dot_tq1_0_act(
  weights : FixedArray[Byte],
  offset : Int32,
  act : ArrayView[Float],
  n : Int32,
) -> Float raise @tensor.Refused {
  if n % QK_TQ != 0 {
    raise @tensor.Refused("TQ1_0 dot requires multiples of \{QK_TQ}, got \{n}")
  }
  let mut total = 0.0F
  for block in 0..<(n / QK_TQ) {
    let at = offset + block * 54
    let d = read_f16(weights, at + 52)
    let base = block * QK_TQ
    let mut acc = 0.0F
    for j in 0..<48 {
      let mut q = @tensor.read_u8(weights, at + j)
      for s in 0..<5 {
        let xi = ((q * 3) >> 8) - 1
        q = (q * 3) & 0xFF
        let av = act[base + s * 48 + j]
        if xi > 0 {
          acc = acc + av
        } else if xi < 0 {
          acc = acc - av
        }
      }
    }
    for j in 0..<4 {
      let mut q = @tensor.read_u8(weights, at + 48 + j)
      for s in 0..<4 {
        let xi = ((q * 3) >> 8) - 1
        q = (q * 3) & 0xFF
        let av = act[base + 240 + s * 4 + j]
        if xi > 0 {
          acc = acc + av
        } else if xi < 0 {
          acc = acc - av
        }
      }
    }
    total = total + acc * d
  }
  total
}
