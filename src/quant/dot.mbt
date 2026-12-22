// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Mixed-precision quantized dot products (`vec_dot`): compute inner products
// directly in integer accumulators per block before applying block scales,
// avoiding full-row float materialization.

///|
/// Block size for legacy `Q4_0` / `Q8_0` blocks.
const QK : Int32 = 32

///|
/// Integer-accumulated dot product of two `Q8_0`-encoded rows of `n` elements.
pub fn vec_dot_q8_0_q8_0(
  a : FixedArray[Byte],
  a_off : Int32,
  b : FixedArray[Byte],
  b_off : Int32,
  n : Int32,
) -> Float raise @tensor.Refused {
  if n % QK != 0 {
    raise @tensor.Refused("vec_dot_q8_0_q8_0 requires multiples of \{QK}")
  }
  let mut acc = 0.0F
  for block in 0..<(n / QK) {
    let pa = a_off + block * 34
    let pb = b_off + block * 34
    let da = @tensor.read_f16(a, pa)
    let db = @tensor.read_f16(b, pb)
    let mut sumi = 0
    for j in 0..<QK {
      sumi = sumi +
        @tensor.read_i8(a, pa + 2 + j) * @tensor.read_i8(b, pb + 2 + j)
    }
    acc = acc + da * db * Float::from_int(sumi)
  }
  acc
}

///|
/// Mixed-precision dot product of a `Q4_0` weight row and a `Q8_0` activation row.
pub fn vec_dot_q4_0_q8_0(
  a : FixedArray[Byte],
  a_off : Int32,
  b : FixedArray[Byte],
  b_off : Int32,
  n : Int32,
) -> Float raise @tensor.Refused {
  if n % QK != 0 {
    raise @tensor.Refused("vec_dot_q4_0_q8_0 requires multiples of \{QK}")
  }
  let mut acc = 0.0F
  for block in 0..<(n / QK) {
    let pa = a_off + block * 18
    let pb = b_off + block * 34
    let da = @tensor.read_f16(a, pa)
    let db = @tensor.read_f16(b, pb)
    let mut sumi = 0
    for j in 0..<16 {
      let q = @tensor.read_u8(a, pa + 2 + j)
      let x0 = (q & 0x0F) - 8
      let x1 = (q >> 4) - 8
      sumi = sumi +
        x0 * @tensor.read_i8(b, pb + 2 + j) +
        x1 * @tensor.read_i8(b, pb + 2 + j + 16)
    }
    acc = acc + da * db * Float::from_int(sumi)
  }
  acc
}

///|
/// Mixed-precision dot product of a `Q4_K` super-block weight row and a `Q8_K`
/// activation row.
pub fn vec_dot_q4_k_q8_k(
  a : FixedArray[Byte],
  a_off : Int32,
  b : FixedArray[Byte],
  b_off : Int32,
  n : Int32,
) -> Float raise @tensor.Refused {
  if n % QK_K != 0 {
    raise @tensor.Refused("vec_dot_q4_k_q8_k requires multiples of \{QK_K}")
  }
  let mut acc = 0.0F
  for block in 0..<(n / QK_K) {
    let pa = a_off + block * 144
    let pb = b_off + block * 292
    let d_a = @tensor.read_f16(a, pa)
    let dmin_a = @tensor.read_f16(a, pa + 2)
    let d_b = Float::reinterpret_from_int(
      @tensor.read_u32_le(b, pb).reinterpret_as_int(),
    )
    let d_all = d_a * d_b
    let dmin_all = dmin_a * d_b
    let mut sidx = 0
    let mut q_off = 0
    for j in 0..<4 {
      let (sc1, m1) = scale_min_k4(a, pa + 4, sidx)
      let (sc2, m2) = scale_min_k4(a, pa + 4, sidx + 1)
      let mut sum1 = 0
      let mut sum2 = 0
      let mut bsum1 = 0
      let mut bsum2 = 0
      let b_base = pb + 4 + j * 64
      for l in 0..<32 {
        let byte = @tensor.read_u8(a, pa + 16 + q_off + l)
        let y1 = @tensor.read_i8(b, b_base + l)
        let y2 = @tensor.read_i8(b, b_base + l + 32)
        sum1 = sum1 + (byte & 0x0F) * y1
        sum2 = sum2 + (byte >> 4) * y2
        bsum1 = bsum1 + y1
        bsum2 = bsum2 + y2
      }
      acc = acc +
        d_all * Float::from_int(sc1 * sum1 + sc2 * sum2) -
        dmin_all * Float::from_int(m1 * bsum1 + m2 * bsum2)
      q_off = q_off + 32
      sidx = sidx + 2
    }
  }
  acc
}

///|
/// Computes the dot product of a quantized weight row (`dtype`) and an `F32`
/// activation row using integer block paths when applicable.
pub fn vec_dot_f32_q(
  dtype~ : @tensor.Dtype,
  a : FixedArray[Byte],
  a_off : Int32,
  b_f32 : FixedArray[Byte],
  b_off : Int32,
  n : Int32,
) -> Float raise @tensor.Refused {
  match dtype {
    @tensor.Q8_0 => {
      let b_vals = Array::make(n, 0.0F)
      for i in 0..<n {
        b_vals[i] = @tensor.read_f32_at(b_f32, b_off / 4 + i)
      }
      let q8 = FixedArray::make(n / QK * 34, b'\x00')
      quantize_q8_0(b_vals[:], q8, 0, n)
      vec_dot_q8_0_q8_0(a, a_off, q8, 0, n)
    }
    @tensor.Q4_0 => {
      let b_vals = Array::make(n, 0.0F)
      for i in 0..<n {
        b_vals[i] = @tensor.read_f32_at(b_f32, b_off / 4 + i)
      }
      let q8 = FixedArray::make(n / QK * 34, b'\x00')
      quantize_q8_0(b_vals[:], q8, 0, n)
      vec_dot_q4_0_q8_0(a, a_off, q8, 0, n)
    }
    @tensor.Q4_K => {
      let b_vals = Array::make(n, 0.0F)
      for i in 0..<n {
        b_vals[i] = @tensor.read_f32_at(b_f32, b_off / 4 + i)
      }
      let q8k = FixedArray::make(n / QK_K * 292, b'\x00')
      quantize_q8_k(b_vals[:], q8k, 0, n)
      vec_dot_q4_k_q8_k(a, a_off, q8k, 0, n)
    }
    _ => {
      let row = FixedArray::make(n, 0.0F)
      dequantize_into(dtype~, image=a, offset=a_off, dst=row, n~)
      let mut acc = 0.0
      for i in 0..<n {
        acc = acc +
          row[i].to_double() *
          @tensor.read_f32_at(b_f32, b_off / 4 + i).to_double()
      }
      Float::from_double(acc)
    }
  }
}
