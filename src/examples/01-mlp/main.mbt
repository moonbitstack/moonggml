// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// A small classifier, built as a graph and run on the backend that needs
// nothing: four features in, a hidden layer of eight, three classes out.
//
// The weights are made up, so the numbers are not a model's; what the program
// shows is the shape of the code a real one would use.

///|
#coverage.skip
fn main raise @tensor.Refused {
  let features = 4
  let hidden = 8
  let classes = 3
  let tokens = 6

  let w1 = weights(features * hidden)
  let w2 = weights(hidden * classes)
  let x = weights(features * tokens)

  let ctx = @graph.Ctx::new()
  let input = ctx.input(
    @tensor.Tensor::from_f32(ne=[features, tokens], data=x, name="x"),
  )
  let first = ctx.input(
    @tensor.Tensor::from_f32(ne=[features, hidden], data=w1, name="w1"),
  )
  let second = ctx.input(
    @tensor.Tensor::from_f32(ne=[hidden, classes], data=w2, name="w2"),
  )
  let h = ctx.mul_mat(first, input)
  let normalised = ctx.rms_norm(h)
  let activated = ctx.silu(normalised)
  let logits = ctx.mul_mat(second, activated)
  let probabilities = ctx.soft_max(logits, scale=1.0F)
  let answer = ctx.argmax(logits)
  let _ = ctx.output(answer)
  let graph = ctx.graph()

  let backend : &@backend.Backend = @cpu.cpu
  let sched = @sched.Sched::fresh(backends=[backend])
  let plan = sched.reserve(graph~)
  sched.compute(graph~)

  println("graph:   \{graph.summary()}")
  println("plan:    \{Show::to_string(plan)}")
  println("input:   \{input.shape_text()}")
  println("hidden:  \{h.shape_text()}")
  println("logits:  \{logits.shape_text()}")
  println("")
  println("logits, one column per token:")
  print_matrix(logits, classes, tokens)
  println("")
  println("probabilities, one column per token:")
  print_matrix(probabilities, classes, tokens)
  println("")
  let picks = []
  for value in answer.to_i32() {
    picks.push(value.to_string())
  }
  println("argmax:  [\{picks.join(", ")}]")
}

///|
/// A made-up weight: a small number that depends only on its index, so two runs
/// and two machines print the same thing.
fn weights(n : Int32) -> Array[Float] {
  let out = Array::make(n, 0.0F)
  for i in 0..<n {
    out[i] = Float::from_int((i * 37 + 11) % 41 - 20) / 40.0F
  }
  out
}

///|
/// Prints a two-dimensional value with the first dimension running down.
fn print_matrix(
  t : @tensor.Tensor,
  rows : Int32,
  columns : Int32,
) -> Unit raise @tensor.Refused {
  let values = t.to_f32()
  for row in 0..<rows {
    let parts = []
    for column in 0..<columns {
      parts.push(fixed(values[row + column * rows]))
    }
    println("  \{parts.join("  ")}")
  }
}

///|
/// Four decimals with a sign, so the columns line up.
fn fixed(value : Float) -> String {
  let scaled = (value.to_double() * 10000.0).round().to_int64().to_int()
  let magnitude = if scaled < 0 { -scaled } else { scaled }
  let whole = magnitude / 10000
  let fraction = magnitude % 10000
  let mut digits = fraction.to_string()
  while digits.length() < 4 {
    digits = "0" + digits
  }
  let sign = if scaled < 0 { "-" } else { " " }
  sign + whole.to_string() + "." + digits
}
