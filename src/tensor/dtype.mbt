// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The element type of a tensor, covering all 42 `moongguf.GgmlType` codes.
///
/// The numeric discriminants match the GGUF wire format directly.
#derive(Debug, Eq)
pub(all) enum Dtype {
  F32 = 0
  F16 = 1
  Q4_0 = 2
  Q4_1 = 3
  Q5_0 = 6
  Q5_1 = 7
  Q8_0 = 8
  Q8_1 = 9
  Q2_K = 10
  Q3_K = 11
  Q4_K = 12
  Q5_K = 13
  Q6_K = 14
  Q8_K = 15
  IQ2_XXS = 16
  IQ2_XS = 17
  IQ3_XXS = 18
  IQ1_S = 19
  IQ4_NL = 20
  IQ3_S = 21
  IQ2_S = 22
  IQ4_XS = 23
  I8 = 24
  I16 = 25
  I32 = 26
  I64 = 27
  F64 = 28
  IQ1_M = 29
  BF16 = 30
  TQ1_0 = 34
  TQ2_0 = 35
  MXFP4 = 39
  NVFP4 = 40
  Q1_0 = 41
  Q2_0 = 42
  F8_E4M3 = 43
  F8_E5M2 = 44
  MXFP6_E2M3 = 45
  MXFP6_E3M2 = 46
  MXFP8_E4M3 = 47
  MXFP8_E5M2 = 48
  UE8M0 = 49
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
    Q8_1 => @moongguf.GgmlType::Q8_1
    Q2_K => @moongguf.GgmlType::Q2_K
    Q3_K => @moongguf.GgmlType::Q3_K
    Q4_K => @moongguf.GgmlType::Q4_K
    Q5_K => @moongguf.GgmlType::Q5_K
    Q6_K => @moongguf.GgmlType::Q6_K
    Q8_K => @moongguf.GgmlType::Q8_K
    IQ2_XXS => @moongguf.GgmlType::IQ2_XXS
    IQ2_XS => @moongguf.GgmlType::IQ2_XS
    IQ3_XXS => @moongguf.GgmlType::IQ3_XXS
    IQ1_S => @moongguf.GgmlType::IQ1_S
    IQ4_NL => @moongguf.GgmlType::IQ4_NL
    IQ3_S => @moongguf.GgmlType::IQ3_S
    IQ2_S => @moongguf.GgmlType::IQ2_S
    IQ4_XS => @moongguf.GgmlType::IQ4_XS
    I8 => @moongguf.GgmlType::I8
    I16 => @moongguf.GgmlType::I16
    I32 => @moongguf.GgmlType::I32
    I64 => @moongguf.GgmlType::I64
    F64 => @moongguf.GgmlType::F64
    IQ1_M => @moongguf.GgmlType::IQ1_M
    BF16 => @moongguf.GgmlType::BF16
    TQ1_0 => @moongguf.GgmlType::TQ1_0
    TQ2_0 => @moongguf.GgmlType::TQ2_0
    MXFP4 => @moongguf.GgmlType::MXFP4
    NVFP4 => @moongguf.GgmlType::NVFP4
    Q1_0 => @moongguf.GgmlType::Q1_0
    Q2_0 => @moongguf.GgmlType::Q2_0
    F8_E4M3 => @moongguf.GgmlType::F8_E4M3
    F8_E5M2 => @moongguf.GgmlType::F8_E5M2
    MXFP6_E2M3 => @moongguf.GgmlType::MXFP6_E2M3
    MXFP6_E3M2 => @moongguf.GgmlType::MXFP6_E3M2
    MXFP8_E4M3 => @moongguf.GgmlType::MXFP8_E4M3
    MXFP8_E5M2 => @moongguf.GgmlType::MXFP8_E5M2
    UE8M0 => @moongguf.GgmlType::UE8M0
  }
}

///|
/// Map from a `moongguf.GgmlType` descriptor (total bijection over all 42 codes).
pub fn Dtype::from_gguf(kind : @moongguf.GgmlType) -> Dtype? {
  match kind {
    @moongguf.GgmlType::F32 => Some(F32)
    @moongguf.GgmlType::F16 => Some(F16)
    @moongguf.GgmlType::Q4_0 => Some(Q4_0)
    @moongguf.GgmlType::Q4_1 => Some(Q4_1)
    @moongguf.GgmlType::Q5_0 => Some(Q5_0)
    @moongguf.GgmlType::Q5_1 => Some(Q5_1)
    @moongguf.GgmlType::Q8_0 => Some(Q8_0)
    @moongguf.GgmlType::Q8_1 => Some(Q8_1)
    @moongguf.GgmlType::Q2_K => Some(Q2_K)
    @moongguf.GgmlType::Q3_K => Some(Q3_K)
    @moongguf.GgmlType::Q4_K => Some(Q4_K)
    @moongguf.GgmlType::Q5_K => Some(Q5_K)
    @moongguf.GgmlType::Q6_K => Some(Q6_K)
    @moongguf.GgmlType::Q8_K => Some(Q8_K)
    @moongguf.GgmlType::IQ2_XXS => Some(IQ2_XXS)
    @moongguf.GgmlType::IQ2_XS => Some(IQ2_XS)
    @moongguf.GgmlType::IQ3_XXS => Some(IQ3_XXS)
    @moongguf.GgmlType::IQ1_S => Some(IQ1_S)
    @moongguf.GgmlType::IQ4_NL => Some(IQ4_NL)
    @moongguf.GgmlType::IQ3_S => Some(IQ3_S)
    @moongguf.GgmlType::IQ2_S => Some(IQ2_S)
    @moongguf.GgmlType::IQ4_XS => Some(IQ4_XS)
    @moongguf.GgmlType::I8 => Some(I8)
    @moongguf.GgmlType::I16 => Some(I16)
    @moongguf.GgmlType::I32 => Some(I32)
    @moongguf.GgmlType::I64 => Some(I64)
    @moongguf.GgmlType::F64 => Some(F64)
    @moongguf.GgmlType::IQ1_M => Some(IQ1_M)
    @moongguf.GgmlType::BF16 => Some(BF16)
    @moongguf.GgmlType::TQ1_0 => Some(TQ1_0)
    @moongguf.GgmlType::TQ2_0 => Some(TQ2_0)
    @moongguf.GgmlType::MXFP4 => Some(MXFP4)
    @moongguf.GgmlType::NVFP4 => Some(NVFP4)
    @moongguf.GgmlType::Q1_0 => Some(Q1_0)
    @moongguf.GgmlType::Q2_0 => Some(Q2_0)
    @moongguf.GgmlType::F8_E4M3 => Some(F8_E4M3)
    @moongguf.GgmlType::F8_E5M2 => Some(F8_E5M2)
    @moongguf.GgmlType::MXFP6_E2M3 => Some(MXFP6_E2M3)
    @moongguf.GgmlType::MXFP6_E3M2 => Some(MXFP6_E3M2)
    @moongguf.GgmlType::MXFP8_E4M3 => Some(MXFP8_E4M3)
    @moongguf.GgmlType::MXFP8_E5M2 => Some(MXFP8_E5M2)
    @moongguf.GgmlType::UE8M0 => Some(UE8M0)
  }
}

///|
/// The wire code defined by the GGUF format.
pub fn Dtype::code(self : Dtype) -> Int32 {
  self.to_gguf().code().reinterpret_as_int()
}

///|
/// The type a GGUF wire code names.
pub fn Dtype::of(code : Int32) -> Dtype raise Refused {
  match @moongguf.GgmlType::of(code.reinterpret_as_uint()) {
    Some(kind) =>
      match Dtype::from_gguf(kind) {
        Some(dt) => dt
        None => raise Refused("no tensor type has code \{code}")
      }
    None => raise Refused("no tensor type has code \{code}")
  }
}

///|
/// The canonical GGUF name of this tensor type.
pub impl Show for Dtype with fn output(self, logger) {
  logger.write_string(self.to_gguf().name())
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
    I8 | I16 | I32 | I64 | UE8M0 => false
    _ => true
  }
}

///|
/// How many bytes a row of `n` elements takes.
///
/// A quantised row has to fill whole blocks; a row of 33 Q4_0 values has no
/// layout and is refused rather than padded.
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
/// Total bytes required by `n_elements` packed contiguously (64-bit safe).
pub fn Dtype::storage_bytes(self : Dtype, n_elements : Int64) -> Int64 {
  self.to_gguf().storage_bytes(n_elements)
}
