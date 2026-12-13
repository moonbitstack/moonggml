// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Half precision, both of them: the 16-bit float the quantised blocks keep
// their scale in, and the truncated 32-bit float some model files carry.
// Conversions are bit exact and round to nearest even, so a value that travels
// through 16 bits and back is the value the file meant.

///|
/// The number a 16-bit float pattern stands for.
pub fn f16_to_f32(bits : Int32) -> Float {
  @fp.F16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
}

///|
/// The 16-bit pattern nearest to `value`, ties to even.
///
/// Values beyond the range of the format become infinities, and values below it
/// become subnormals down to 2^-24 before flushing to zero, which is what the
/// hardware and the reference implementation do.
pub fn f32_to_f16_bits(value : Float) -> Int32 {
  @fp.F16::of_f32(value).to_bits().reinterpret_as_int()
}

///|
/// The number a truncated 32-bit float pattern stands for.
pub fn bf16_to_f32(bits : Int32) -> Float {
  @fp.Bf16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
}

///|
/// The truncated pattern nearest to `value`, ties to even.
pub fn f32_to_bf16_bits(value : Float) -> Int32 {
  @fp.Bf16::of_f32(value).to_bits().reinterpret_as_int()
}
