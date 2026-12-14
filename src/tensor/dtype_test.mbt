// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "every type has the code the format assigns" {
  let expected = {
    "F32": 0,
    "F16": 1,
    "Q4_0": 2,
    "Q4_1": 3,
    "Q5_0": 6,
    "Q5_1": 7,
    "Q8_0": 8,
    "Q2_K": 10,
    "Q3_K": 11,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "Q8_K": 15,
    "IQ4_NL": 20,
    "IQ4_XS": 23,
    "I32": 26,
    "BF16": 30,
  }
  for name, code in expected {
    let dtype = @tensor.Dtype::of(code)
    assert_eq(Show::to_string(dtype), name)
    assert_eq(dtype.code(), code)
  }
}

///|
test "a code no type has is refused" {
  let mut said = ""
  try {
    let _ = @tensor.Dtype::of(5)
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "no tensor type has code 5")
}

///|
test "a block is as large as the format says" {
  let cases = [
    (@tensor.F32, 1, 4),
    (@tensor.F16, 1, 2),
    (@tensor.BF16, 1, 2),
    (@tensor.I32, 1, 4),
    (@tensor.Q4_0, 32, 18),
    (@tensor.Q4_1, 32, 20),
    (@tensor.Q5_0, 32, 22),
    (@tensor.Q5_1, 32, 24),
    (@tensor.Q8_0, 32, 34),
    (@tensor.Q2_K, 256, 84),
    (@tensor.Q3_K, 256, 110),
    (@tensor.Q4_K, 256, 144),
    (@tensor.Q5_K, 256, 176),
    (@tensor.Q6_K, 256, 210),
    (@tensor.Q8_K, 256, 292),
    (@tensor.IQ4_NL, 32, 18),
    (@tensor.IQ4_XS, 256, 136),
  ]
  for entry in cases {
    let (dtype, elements, bytes) = entry
    assert_eq(dtype.block_size(), elements)
    assert_eq(dtype.block_bytes(), bytes)
  }
}

///|
test "a row is a whole number of blocks" {
  assert_eq(@tensor.Q4_0.row_bytes(64), 36)
  assert_eq(@tensor.Q6_K.row_bytes(256), 210)
  assert_eq(@tensor.Q6_K.row_bytes(512), 420)
  assert_eq(@tensor.F32.row_bytes(7), 28)
}

///|
test "a row that does not fill a block is refused" {
  let mut said = ""
  try {
    let _ = @tensor.Q4_0.row_bytes(33)
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "Q4_0 rows hold 32 elements each; 33 does not fill one")
}

///|
test "a type is quantised or it is not" {
  assert_eq(@tensor.Q4_0.is_quantized(), true)
  assert_eq(@tensor.Q6_K.is_quantized(), true)
  assert_eq(@tensor.F32.is_quantized(), false)
  assert_eq(@tensor.I32.is_float(), false)
  assert_eq(@tensor.BF16.is_float(), true)
}
