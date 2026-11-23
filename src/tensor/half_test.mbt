// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn f16(n : Int32) -> Float {
  @tensor.f16_to_f32(n)
}

///|
test "f16 to float: the landmarks of the format" {
  assert_eq(f16(0x3C00).to_double(), 1.0)
  assert_eq(f16(0xC000).to_double(), -2.0)
  assert_eq(f16(0x3800).to_double(), 0.5)
  assert_eq(f16(0x7BFF).to_double(), 65504.0)
  assert_eq(f16(0x0400).to_double(), 6.103515625e-05)
  assert_eq(f16(0x0001).to_double(), 5.960464477539063e-08)
  assert_eq(f16(0x0000).to_double(), 0.0)
  assert_eq(f16(0x03FF).to_double(), 6.097555160522461e-05)
}

///|
test "half to float then back is the same pattern" {
  for bits in [0x0000, 0x0001, 0x03FF, 0x0400, 0x3555, 0x3C00, 0x7BFF, 0x7C00] {
    assert_eq(@tensor.f32_to_f16_bits(@tensor.f16_to_f32(bits)), bits)
  }
}

///|
test "float to half rounds to even" {
  // One ulp more than 1, and the first float that rounds up from it.
  assert_eq(@tensor.f32_to_f16_bits(1.00048828125), 0x3C00)
  assert_eq(@tensor.f32_to_f16_bits(1.0009765625), 0x3C01)
  assert_eq(@tensor.f32_to_f16_bits(100000.0), 0x7C00)
  assert_eq(@tensor.f32_to_f16_bits(-100000.0), 0xFC00)
  assert_eq(@tensor.f32_to_f16_bits(1.0e-9), 0x0000)
}

///|
test "bf16 keeps the top half of the pattern" {
  assert_eq(@tensor.bf16_to_f32(0x3F80).to_double(), 1.0)
  assert_eq(@tensor.bf16_to_f32(0xBFC0).to_double(), -1.5)
  assert_eq(@tensor.f32_to_bf16_bits(1.0), 0x3F80)
  assert_eq(@tensor.f32_to_bf16_bits(-1.5), 0xBFC0)
  // Halfway at bf16 resolution: ties go to the even pattern.
  assert_eq(@tensor.f32_to_bf16_bits(1.00390625), 0x3F80)
  assert_eq(@tensor.f32_to_bf16_bits(1.0078125), 0x3F81)
}
