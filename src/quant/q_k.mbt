///|
/// The elements in one block of the K-quant family.
const QK_K : Int32 = 256

// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// The K-quants: 256 elements in a super-block, with a scale (and for two of the
// formats a minimum) per 16 or 32 elements, themselves quantised into the
// super-block's header.

///|
/// The block of Q2_K: 16 scales and mins packed a byte each, 2-bit values, and
/// the two super-block scales at the end.
fn dequantize_q2_k(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / QK_K) {
    let at = offset + block * 84
    let d = @tensor.read_f16(image, at + 80)
    let min = @tensor.read_f16(image, at + 82)
    let mut sidx = 0
    let mut q = 0
    for half in 0..<2 {
      let mut shift = 0
      let base = dst_index + block * QK_K + half * 128
      for j in 0..<4 {
        let sc = @tensor.read_u8(image, at + sidx)
        sidx = sidx + 1
        let dl = d * Float::from_int(sc & 0x0F)
        let ml = min * Float::from_int(sc >> 4)
        for l in 0..<16 {
          let v = (@tensor.read_u8(image, at + 16 + q + l) >> shift) & 3
          dst[base + j * 32 + l] = dl * Float::from_int(v) - ml
        }
        let sc = @tensor.read_u8(image, at + sidx)
        sidx = sidx + 1
        let dl = d * Float::from_int(sc & 0x0F)
        let ml = min * Float::from_int(sc >> 4)
        for l in 0..<16 {
          let v = (@tensor.read_u8(image, at + 16 + q + l + 16) >> shift) & 3
          dst[base + j * 32 + l + 16] = dl * Float::from_int(v) - ml
        }
        shift = shift + 2
      }
      q = q + 32
    }
  }
}

///|
/// The block of Q3_K: 16 six-bit scales reshuffled out of 12 bytes, a sign bit
/// per element, and 2-bit values.
fn dequantize_q3_k(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  let kmask1 = 0x03030303U
  let kmask2 = 0x0F0F0F0FU
  for block in 0..<(n / QK_K) {
    let at = offset + block * 110
    let d_all = @tensor.read_f16(image, at + 108)
    let b0 = @tensor.read_u32_le(image, at + 96)
    let b1 = @tensor.read_u32_le(image, at + 100)
    let b2 = @tensor.read_u32_le(image, at + 104)
    let aux = [
      (b0 & kmask2) | (((b2 >> 0) & kmask1) << 4),
      (b1 & kmask2) | (((b2 >> 2) & kmask1) << 4),
      ((b0 >> 4) & kmask2) | (((b2 >> 4) & kmask1) << 4),
      ((b1 >> 4) & kmask2) | (((b2 >> 6) & kmask1) << 4),
    ]
    let mut sidx = 0
    let mut q = 0
    let mut m = 1
    for half in 0..<2 {
      let mut shift = 0
      let base = dst_index + block * QK_K + half * 128
      for j in 0..<4 {
        let dl = d_all * Float::from_int(aux_byte(aux, sidx) - 32)
        sidx = sidx + 1
        for l in 0..<16 {
          let v = ((@tensor.read_u8(image, at + 32 + q + l) >> shift) & 3) -
            (if (@tensor.read_u8(image, at + l) & m) != 0 { 0 } else { 4 })
          dst[base + j * 32 + l] = dl * Float::from_int(v)
        }
        let dl = d_all * Float::from_int(aux_byte(aux, sidx) - 32)
        sidx = sidx + 1
        for l in 0..<16 {
          let v = ((@tensor.read_u8(image, at + 32 + q + l + 16) >> shift) & 3) -
            (if (@tensor.read_u8(image, at + l + 16) & m) != 0 { 0 } else { 4 })
          dst[base + j * 32 + l + 16] = dl * Float::from_int(v)
        }
        shift = shift + 2
        m = m << 1
      }
      q = q + 32
    }
  }
}

///|
/// The block of Q4_K: eight scales and eight mins of six bits each, then 4-bit
/// values.
fn dequantize_q4_k(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / QK_K) {
    let at = offset + block * 144
    let d = @tensor.read_f16(image, at)
    let min = @tensor.read_f16(image, at + 2)
    let mut sidx = 0
    let mut q = 0
    for j in 0..<4 {
      let (sc1, m1) = scale_min_k4(image, at + 4, sidx)
      let (sc2, m2) = scale_min_k4(image, at + 4, sidx + 1)
      let d1 = d * Float::from_int(sc1)
      let b1 = min * Float::from_int(m1)
      let d2 = d * Float::from_int(sc2)
      let b2 = min * Float::from_int(m2)
      let base = dst_index + block * QK_K + j * 64
      for l in 0..<32 {
        let byte = @tensor.read_u8(image, at + 16 + q + l)
        dst[base + l] = d1 * Float::from_int(byte & 0x0F) - b1
        dst[base + l + 32] = d2 * Float::from_int(byte >> 4) - b2
      }
      q = q + 32
      sidx = sidx + 2
    }
  }
}

///|
/// The block of Q5_K: as Q4_K, with a fifth bit per element.
fn dequantize_q5_k(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / QK_K) {
    let at = offset + block * 176
    let d = @tensor.read_f16(image, at)
    let min = @tensor.read_f16(image, at + 2)
    let mut sidx = 0
    let mut q = 0
    let mut u1 = 1
    let mut u2 = 2
    for j in 0..<4 {
      let (sc1, m1) = scale_min_k4(image, at + 4, sidx)
      let (sc2, m2) = scale_min_k4(image, at + 4, sidx + 1)
      let d1 = d * Float::from_int(sc1)
      let b1 = min * Float::from_int(m1)
      let d2 = d * Float::from_int(sc2)
      let b2 = min * Float::from_int(m2)
      let base = dst_index + block * QK_K + j * 64
      for l in 0..<32 {
        let byte = @tensor.read_u8(image, at + 48 + q + l)
        let high = @tensor.read_u8(image, at + 16 + l)
        let low1 = byte & 0x0F
        let low2 = byte >> 4
        let q1 = low1 + (if (high & u1) != 0 { 16 } else { 0 })
        let q2 = low2 + (if (high & u2) != 0 { 16 } else { 0 })
        dst[base + l] = d1 * Float::from_int(q1) - b1
        dst[base + l + 32] = d2 * Float::from_int(q2) - b2
      }
      q = q + 32
      sidx = sidx + 2
      u1 = u1 << 2
      u2 = u2 << 2
    }
  }
}

///|
/// The block of Q6_K: 16 signed scales of eight bits each, 6-bit values, one
/// super-block scale.
fn dequantize_q6_k(
  image : FixedArray[Byte],
  offset : Int32,
  dst : FixedArray[Float],
  dst_index : Int32,
  n : Int32,
) -> Unit {
  for block in 0..<(n / QK_K) {
    let at = offset + block * 210
    let d = @tensor.read_f16(image, at + 208)
    for half in 0..<2 {
      let base = dst_index + block * QK_K + half * 128
      let ql = at + half * 64
      let qh = at + 128 + half * 32
      let sc = at + 192 + half * 8
      for l in 0..<32 {
        let sidx = l / 16
        let high = @tensor.read_u8(image, qh + l)
        let q1 = (
            (@tensor.read_u8(image, ql + l) & 0x0F) | (((high >> 0) & 3) << 4)
          ) -
          32
        let q2 = (
            (@tensor.read_u8(image, ql + l + 32) & 0x0F) |
            (((high >> 2) & 3) << 4)
          ) -
          32
        let q3 = (
            (@tensor.read_u8(image, ql + l) >> 4) | (((high >> 4) & 3) << 4)
          ) -
          32
        let q4 = (
            (@tensor.read_u8(image, ql + l + 32) >> 4) |
            (((high >> 6) & 3) << 4)
          ) -
          32
        let s = d * Float::from_int(@tensor.read_i8(image, sc + sidx))
        dst[base + l] = s * Float::from_int(q1)
        dst[base + l + 32] = d *
          Float::from_int(@tensor.read_i8(image, sc + sidx + 2)) *
          Float::from_int(q2)
        dst[base + l + 64] = d *
          Float::from_int(@tensor.read_i8(image, sc + sidx + 4)) *
          Float::from_int(q3)
        dst[base + l + 96] = d *
          Float::from_int(@tensor.read_i8(image, sc + sidx + 6)) *
          Float::from_int(q4)
      }
    }
  }
}

///|
/// One of the eight scale/minimum pairs Q4_K and Q5_K keep in twelve bytes: the
/// first four put each pair in a byte, the last four steal bits from a neighbour.
fn scale_min_k4(
  image : FixedArray[Byte],
  at : Int32,
  j : Int32,
) -> (Int32, Int32) {
  if j < 4 {
    (
      @tensor.read_u8(image, at + j) & 63,
      @tensor.read_u8(image, at + j + 4) & 63,
    )
  } else {
    (
      (@tensor.read_u8(image, at + j + 4) & 0x0F) |
      (@tensor.read_u8(image, at + j - 4) >> 6 << 4),
      (@tensor.read_u8(image, at + j + 4) >> 4) |
      (@tensor.read_u8(image, at + j) >> 6 << 4),
    )
  }
}

///|
/// One of the sixteen scales Q3_K keeps packed into four words, as a signed
/// byte.
fn aux_byte(aux : Array[UInt32], k : Int32) -> Int32 {
  let byte = (aux[k / 4] >> (k % 4 * 8)) & 0xFFU
  let v = byte.reinterpret_as_int()
  if v >= 128 {
    v - 256
  } else {
    v
  }
}
