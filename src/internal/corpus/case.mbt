// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// The reference corpus: what an outside implementation computed for every
// operation, written down as bit patterns so the comparison carries no rounding
// of its own. The data is generated; the code that replays it is here.

///|
/// Which operation a case exercises. The names are the operations' names.
#derive(Debug, Eq)
pub(all) enum Kind {
  Dequantize
  Quantize
  MulMat
  GetRows
  Add
  Mul
  Scale
  RmsNorm
  Norm
  SoftMax
  Silu
  Gelu
  SwiGlu
  Cpy
  Cont
  Permute
  Transpose
  View
  Reshape
  ArgMax
  Rope
  RopeNeoX
}

///|
/// One case: the inputs, the shapes, and what the reference produced.
///
/// Floats travel as the bit patterns of their 32-bit form, so a comparison is
/// exact where the arithmetic is exact and a relative tolerance where it is not.
pub(all) struct Case {
  name : String
  kind : Kind
  dtype : @tensor.Dtype
  ///
  /// The shape of the result.
  ne : Array[Int32]
  ///
  /// The bits of the first input, when it is a float tensor.
  src : Array[Int32]
  ///
  /// The bits of the second input, when there is one.
  src1 : Array[Int32]
  ///
  /// The bytes of the first input, when it is a quantised tensor.
  raw : Array[Int32]
  ///
  /// Whole numbers the operation needs: the axes of a permutation, the
  /// dimensions a rotation turns, the shape of an input the result does not
  /// carry.
  aux : Array[Int32]
  ///
  /// The shape of the first input, when the result's shape does not imply it.
  shape : Array[Int32]
  ///
  /// Row numbers, for the gather.
  ids : Array[Int32]
  ///
  /// The bits of the operation's own numbers: a scale, an epsilon, the rotation
  /// frequencies.
  param : Array[Int32]
  ///
  /// The bits of an additive mask.
  mask : Array[Int32]
  ///
  /// The bits the reference produced.
  out : Array[Int32]
  ///
  /// The whole numbers the reference produced, for the argmax.
  ints : Array[Int32]
  ///
  /// The bytes the reference produced, for the writer.
  out_bytes : Array[Int32]
}

///|
/// The number of cases in the corpus.
pub fn case_count() -> Int32 {
  cases().length()
}
