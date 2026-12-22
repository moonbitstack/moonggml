// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The element type of a tensor.
///
/// The numbers are the ones the GGUF format assigns, so a code read from a file
/// is checked against them directly instead of through a table.
#derive(Debug, Eq)
pub(all) enum Dtype {
  F32 = 0
  F16 = 1
  Q4_0 = 2
  Q4_1 = 3
  Q5_0 = 6
  Q5_1 = 7
  Q8_0 = 8
  Q2_K = 10
  Q3_K = 11
  Q4_K = 12
  Q5_K = 13
  Q6_K = 14
  Q8_K = 15
  IQ4_NL = 20
  IQ4_XS = 23
  I32 = 26
  BF16 = 30
}

///|
/// Map to the shared GGUF wire type descriptor in `moongguf`.
pub fn Dtype::to_gguf(self : Dtype) -> @moongguf.GgmlType {
  match self {
    F32 => @moongguf.GgmlType::F32
    F16 => @moongguf.GgmlType::F16
    Q4_0 => @moongguf.GgmlType::Q4_0
    Q4_1 => @moongguf.GgmlType::Q4_1
    Q5_0 => @moongguf.GgmlType::Q5_0
    Q5_1 => @moongguf.GgmlType::Q5_1
    Q8_0 => @moongguf.GgmlType::Q8_0
    Q2_K => @moongguf.GgmlType::Q2_K
    Q3_K => @moongguf.GgmlType::Q3_K
    Q4_K => @moongguf.GgmlType::Q4_K
    Q5_K => @moongguf.GgmlType::Q5_K
    Q6_K => @moongguf.GgmlType::Q6_K
    Q8_K => @moongguf.GgmlType::Q8_K
    IQ4_NL => @moongguf.GgmlType::IQ4_NL
    IQ4_XS => @moongguf.GgmlType::IQ4_XS
    I32 => @moongguf.GgmlType::I32
    BF16 => @moongguf.GgmlType::BF16
  }
}

///|
/// Map from a `moongguf.GgmlType` descriptor when supported by `moonggml`.
pub fn Dtype::from_gguf(kind : @moongguf.GgmlType) -> Dtype? {
  match kind {
    @moongguf.GgmlType::F32 => Some(F32)
    @moongguf.GgmlType::F16 => Some(F16)
    @moongguf.GgmlType::Q4_0 => Some(Q4_0)
    @moongguf.GgmlType::Q4_1 => Some(Q4_1)
    @moongguf.GgmlType::Q5_0 => Some(Q5_0)
    @moongguf.GgmlType::Q5_1 => Some(Q5_1)
    @moongguf.GgmlType::Q8_0 => Some(Q8_0)
    @moongguf.GgmlType::Q2_K => Some(Q2_K)
    @moongguf.GgmlType::Q3_K => Some(Q3_K)
    @moongguf.GgmlType::Q4_K => Some(Q4_K)
    @moongguf.GgmlType::Q5_K => Some(Q5_K)
    @moongguf.GgmlType::Q6_K => Some(Q6_K)
    @moongguf.GgmlType::Q8_K => Some(Q8_K)
    @moongguf.GgmlType::IQ4_NL => Some(IQ4_NL)
    @moongguf.GgmlType::IQ4_XS => Some(IQ4_XS)
    @moongguf.GgmlType::I32 => Some(I32)
    @moongguf.GgmlType::BF16 => Some(BF16)
    _ => None
  }
}

///|
/// The code the format and the reference implementation use.
pub fn Dtype::code(self : Dtype) -> Int32 {
  self.to_gguf().code().reinterpret_as_int()
}

///|
/// The type a code names.
pub fn Dtype::of(code : Int32) -> Dtype raise Refused {
  match code {
    0 => F32
    1 => F16
    2 => Q4_0
    3 => Q4_1
    6 => Q5_0
    7 => Q5_1
    8 => Q8_0
    10 => Q2_K
    11 => Q3_K
    12 => Q4_K
    13 => Q5_K
    14 => Q6_K
    15 => Q8_K
    20 => IQ4_NL
    23 => IQ4_XS
    26 => I32
    30 => BF16
    _ => raise Refused("no tensor type has code \{code}")
  }
}

///|
/// The name the format gives the type, which is also what a table in a document
/// and a reader's log should show.
pub impl Show for Dtype with fn output(self, logger) {
  match self {
    F32 => logger.write_string("F32")
    F16 => logger.write_string("F16")
    Q4_0 => logger.write_string("Q4_0")
    Q4_1 => logger.write_string("Q4_1")
    Q5_0 => logger.write_string("Q5_0")
    Q5_1 => logger.write_string("Q5_1")
    Q8_0 => logger.write_string("Q8_0")
    Q2_K => logger.write_string("Q2_K")
    Q3_K => logger.write_string("Q3_K")
    Q4_K => logger.write_string("Q4_K")
    Q5_K => logger.write_string("Q5_K")
    Q6_K => logger.write_string("Q6_K")
    Q8_K => logger.write_string("Q8_K")
    IQ4_NL => logger.write_string("IQ4_NL")
    IQ4_XS => logger.write_string("IQ4_XS")
    I32 => logger.write_string("I32")
    BF16 => logger.write_string("BF16")
  }
}

///|
/// How many elements one block holds: delegated to `@moongguf.GgmlType::block_size`.
pub fn Dtype::block_size(self : Dtype) -> Int32 {
  self.to_gguf().block_size()
}

///|
/// How many bytes one block occupies: delegated to `@moongguf.GgmlType::bytes_per_block`.
pub fn Dtype::block_bytes(self : Dtype) -> Int32 {
  self.to_gguf().bytes_per_block()
}

///|
/// Whether the type stores quantised blocks rather than plain elements.
pub fn Dtype::is_quantized(self : Dtype) -> Bool {
  self.block_size() > 1
}

///|
/// Whether the type stores floating point numbers, quantised or not.
pub fn Dtype::is_float(self : Dtype) -> Bool {
  match self {
    I32 => false
    _ => true
  }
}

///|
/// How many bytes a row of `n` elements takes.
///
/// A quantised row has to fill whole blocks; a row of 33 Q4_0 values has no
/// layout and is refused rather than padded, because the padding would travel
/// with the tensor into every kernel.
pub fn Dtype::row_bytes(self : Dtype, n : Int32) -> Int32 raise Refused {
  let block = self.block_size()
  if n % block != 0 {
    raise Refused(
      "\{self} rows hold \{block} elements each; \{n} does not fill one",
    )
  }
  n / block * self.block_bytes()
}

///|
/// The number a 16-bit IEEE float bit pattern stands for (delegated to `@fp.F16`).
pub fn f16_to_f32(bits : Int32) -> Float {
  @fp.F16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
}

///|
/// The 16-bit IEEE float pattern nearest to `value`, ties to even (`@fp.F16`).
pub fn f32_to_f16_bits(value : Float) -> Int32 {
  @fp.F16::of_f32(value).to_bits().reinterpret_as_int()
}

///|
/// The number a truncated 16-bit bfloat bit pattern stands for (`@fp.Bf16`).
pub fn bf16_to_f32(bits : Int32) -> Float {
  @fp.Bf16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
}

///|
/// The truncated bfloat pattern nearest to `value`, ties to even (`@fp.Bf16`).
pub fn f32_to_bf16_bits(value : Float) -> Int32 {
  @fp.Bf16::of_f32(value).to_bits().reinterpret_as_int()
}
