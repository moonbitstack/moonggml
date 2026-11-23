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
  I32 = 26
  BF16 = 30
}

///|
/// The code the format and the reference implementation use.
pub fn Dtype::code(self : Dtype) -> Int32 {
  match self {
    F32 => 0
    F16 => 1
    Q4_0 => 2
    Q4_1 => 3
    Q5_0 => 6
    Q5_1 => 7
    Q8_0 => 8
    Q2_K => 10
    Q3_K => 11
    Q4_K => 12
    Q5_K => 13
    Q6_K => 14
    I32 => 26
    BF16 => 30
  }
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
    I32 => logger.write_string("I32")
    BF16 => logger.write_string("BF16")
  }
}

///|
/// How many elements one block holds: one for the plain types, 32 for the
/// five-bit and smaller formats, 256 for the K-quants.
pub fn Dtype::block_size(self : Dtype) -> Int32 {
  match self {
    F32 | F16 | BF16 | I32 => 1
    Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 => 32
    Q2_K | Q3_K | Q4_K | Q5_K | Q6_K => 256
  }
}

///|
/// How many bytes one block occupies: the element size for the plain types, the
/// size the layout pads each block to otherwise.
pub fn Dtype::block_bytes(self : Dtype) -> Int32 {
  match self {
    F32 | I32 => 4
    F16 | BF16 => 2
    Q4_0 => 18
    Q4_1 => 20
    Q5_0 => 22
    Q5_1 => 24
    Q8_0 => 34
    Q2_K => 84
    Q3_K => 110
    Q4_K => 144
    Q5_K => 176
    Q6_K => 210
  }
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
