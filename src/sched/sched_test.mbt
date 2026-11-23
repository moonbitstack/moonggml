// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn two_layers() -> (@graph.Ctx, @tensor.Tensor, @tensor.Tensor) raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(@tensor.Tensor::from_f32(ne=[4], data=Array::make(4, 1.0F)))
  let y = ctx.silu(x)
  let z = ctx.scale(y, scale=2.0F)
  (ctx, y, z)
}

///|
fn backend_of(vector : Bool) -> &@backend.Backend {
  if vector {
    @cpu.cpu
  } else {
    @cpu.Cpu::new(vector=false)
  }
}

///|
test "a graph on one backend is one slice" {
  let (ctx, _, _) = two_layers()
  let backend = backend_of(true)
  let sched = @sched.Sched::fresh(backends=[backend])
  let slices = sched.split(graph=ctx.graph())
  assert_eq(slices.length(), 1)
  assert_eq(slices[0].first(), 0)
  assert_eq(slices[0].last(), 2)
  assert_eq(slices[0].len(), 2)
  assert_eq(slices[0].backend().name(), "cpu")
}

///|
test "a graph with nothing in it splits into nothing" {
  let ctx = @graph.Ctx::new()
  let sched = @sched.Sched::fresh(backends=[backend_of(true)])
  assert_eq(sched.split(graph=ctx.graph()).length(), 0)
}

///|
test "a value pinned to another backend cuts the graph" {
  let (ctx, y, _) = two_layers()
  let first = backend_of(true)
  let second = backend_of(false)
  let sched = @sched.Sched::new(backends=[first, second], planner=@plan.fresh)
  sched.set_tensor_backend(tensor=y, backend=second)
  let slices = sched.split(graph=ctx.graph())
  assert_eq(slices.length(), 2)
  assert_eq(slices[0].backend().name(), "cpu")
}

///|
test "reserving gives every intermediate a place and leaves the inputs alone" {
  let (ctx, y, z) = two_layers()
  let sched = @sched.Sched::fresh(backends=[backend_of(true)])
  assert_eq(sched.plan() is None, true)
  let plan = sched.reserve(graph=ctx.graph())
  assert_eq(plan.slots().length(), 2)
  assert_eq(sched.plan() is None, false)
  assert_eq(y.storage() is None, false)
  assert_eq(z.storage() is None, false)
}

///|
test "computing a graph fills its values" {
  let (ctx, _, z) = two_layers()
  let sched = @sched.Sched::fresh(backends=[backend_of(true)])
  sched.compute(graph=ctx.graph())
  let values = z.to_f32()
  // silu(1) = 0.7310586, doubled.
  assert_eq(values[0] > 1.462F && values[0] < 1.4622F, true)
}

///|
test "a schedule needs a backend" {
  let mut said = ""
  try {
    let backends : Array[&@backend.Backend] = []
    let _ = @sched.Sched::fresh(backends~)
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "a schedule needs at least one backend")
}

///|
test "a backend the schedule does not know is refused" {
  let (_, y, _) = two_layers()
  let sched = @sched.Sched::fresh(backends=[backend_of(true)])
  let mut said = ""
  sched.set_tensor_backend(tensor=y, backend=backend_of(false)) catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "backend cpu is not one this schedule knows")
}
