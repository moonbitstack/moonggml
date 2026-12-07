// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "the preview is eighteen bytes, upper case, one space apart" {
  let buf = FixedArray::make(20, b'\x00')
  @tensor.write_u8(buf, 0, 0xAB)
  @tensor.write_u8(buf, 1, 0x01)
  let parts = hex_preview(buf, 18).split(" ").collect()
  assert_eq(parts.length(), 18)
  assert_eq(parts[0].to_owned(), "AB")
  assert_eq(parts[1].to_owned(), "01")
}

///|
test "a number list is rounded to five places and bracketed" {
  let values : Array[Float] = [1.0, -0.5, 0.84147096]
  assert_eq(list_text(values), "[1, -0.5, 0.84147]")
}

///|
test "a float row keeps its numbers, a half row keeps one step" {
  let sample : Array[Float] = []
  for i in 0..<32 {
    sample.push(Float::from_double((i.to_double() - 15.5) * 0.085))
  }
  let (_, exact, float_kind, float_values) = block_image(@tensor.F32, sample)
  assert_eq(exact, 0.0)
  assert_eq(float_kind, "roundtrip")
  assert_eq(float_values.length(), 32)

  let (_, half, half_kind, _) = block_image(@tensor.Q8_0, sample)
  assert_eq(half_kind, "roundtrip")
  assert_eq(half > 0.0 && half < 0.01, true)

  // A K-block has no writer here, so the probe reports what it unpacks to.
  let (_, _, k_kind, k_values) = block_image(@tensor.Q4_K, sample)
  assert_eq(k_kind, "peak")
  assert_eq(k_values.length(), 32)
}

///|
test "every die on the wafer answers with its own format" {
  let codes = ["F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_K"]
  for code in codes {
    let answer = probe_wafer_die(code)
    assert_eq(answer.contains("\"ok\":true"), true)
    assert_eq(answer.contains("\"dtype\":\"\{code}\""), true)
  }
}

///|
test "a block format that is not on the wafer falls back to Q8_0" {
  let answer = probe_wafer_die("Q2_K")
  assert_eq(answer.contains("\"dtype\":\"Q8_0\""), true)
  assert_eq(answer.contains("\"ggufCode\":8"), true)
}

///|
test "the probe reports the row geometry of the format it was asked for" {
  let q8 = probe_wafer_die("Q8_0")
  assert_eq(q8.contains("\"blockSize\":32"), true)
  assert_eq(q8.contains("\"blockBytes\":34"), true)
  assert_eq(q8.contains("\"row256Bytes\":272"), true)

  let q4k = probe_wafer_die("Q4_K")
  assert_eq(q4k.contains("\"blockSize\":256"), true)
  assert_eq(q4k.contains("\"row256Bytes\":144"), true)
}

///|
test "the plan names the steps in order and the peak is the widest moment" {
  let answer = probe_wafer_die("Q8_0")
  assert_eq(answer.contains("\"steps\":3"), true)
  assert_eq(answer.contains("\"name\":\"mul_mat · 3x2\""), true)
  assert_eq(answer.contains("\"name\":\"rms_norm · 3x2\""), true)
  assert_eq(answer.contains("\"name\":\"silu · 3x2\""), true)
  assert_eq(answer.contains("\"peakBytes\":64"), true)
}

///|
test "the graph runs and the rotation turns the second token" {
  let answer = probe_wafer_die("Q4_0")
  assert_eq(answer.contains("mul_mat -> rms_norm -> silu"), true)
  assert_eq(answer.contains("0.84147"), true)
  assert_eq(answer.contains("0.5403"), true)
}
