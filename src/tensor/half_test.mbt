// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn f16(n : Int32) -> Float {
  @fp.F16::from_bits(n.reinterpret_as_uint() & 0xFFFFU).to_f32()
}

///|
fn to_f16_bits(v : Float) -> Int32 {
  @fp.F16::of_f32(v).to_bits().reinterpret_as_int()
}

///|
fn bf16(n : Int32) -> Float {
  @fp.Bf16::from_bits(n.reinterpret_as_uint() & 0xFFFFU).to_f32()
}

///|
fn to_bf16_bits(v : Float) -> Int32 {
  @fp.Bf16::of_f32(v).to_bits().reinterpret_as_int()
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
    assert_eq(to_f16_bits(f16(bits)), bits)
  }
}

///|
test "float to half rounds to even" {
  assert_eq(to_f16_bits(1.00048828125), 0x3C00)
  assert_eq(to_f16_bits(1.0009765625), 0x3C01)
  assert_eq(to_f16_bits(100000.0), 0x7C00)
  assert_eq(to_f16_bits(-100000.0), 0xFC00)
  assert_eq(to_f16_bits(1.0e-9), 0x0000)
}

///|
test "bf16 keeps the top half of the pattern" {
  assert_eq(bf16(0x3F80).to_double(), 1.0)
  assert_eq(bf16(0xBFC0).to_double(), -1.5)
  assert_eq(to_bf16_bits(1.0), 0x3F80)
  assert_eq(to_bf16_bits(-1.5), 0xBFC0)
  assert_eq(to_bf16_bits(1.00390625), 0x3F80)
  assert_eq(to_bf16_bits(1.0078125), 0x3F81)
}
