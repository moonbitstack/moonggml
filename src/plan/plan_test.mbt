// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "a graph with nothing in it plans nothing" {
  let ctx = @graph.Ctx::new()
  let plan = @plan.fresh.plan(graph=ctx.graph())
  assert_eq(plan.slots().length(), 0)
  assert_eq(plan.peak_bytes(), 0)
}

///|
test "every intermediate gets a slot and a lifetime" {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32(ne=[4], data=Array::make(4, 1.0F))
  let x = ctx.input(a)
  let y = ctx.silu(x)
  let _ = ctx.rms_norm(y)
  let plan = @plan.fresh.plan(graph=ctx.graph())
  let slots = plan.slots()
  assert_eq(slots.length(), 2)
  assert_eq(slots[0].first, 0)
  assert_eq(slots[0].last, 1)
  assert_eq(slots[1].first, 1)
  assert_eq(slots[1].last, 1)
  // Four floats padded to the sixteen-byte alignment.
  assert_eq(slots[0].bytes, 16)
  assert_eq(plan.peak_bytes(), 32)
}

///|
test "a kept value lives to the end" {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32(ne=[4], data=Array::make(4, 1.0F))
  let x = ctx.input(a)
  let y = ctx.silu(x)
  let _ = ctx.output(y)
  let _ = ctx.gelu(y)
  let plan = @plan.fresh.plan(graph=ctx.graph())
  assert_eq(plan.slots()[0].last, 1)
}

///|
test "the alignment is a decision the plan records" {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32(ne=[6], data=Array::make(6, 1.0F))
  let x = ctx.input(a)
  let _ = ctx.silu(x)
  let loose = @plan.Fresh::new(align=1)
  let aligned = @plan.Fresh::new(align=64)
  assert_eq(loose.plan(graph=ctx.graph()).slots()[0].bytes, 24)
  assert_eq(aligned.plan(graph=ctx.graph()).slots()[0].bytes, 64)
}

///|
test "an alignment below one byte is refused" {
  let mut said = ""
  try {
    let _ = @plan.Fresh::new(align=0)
  } catch {
    @tensor.Refused(message) => said = message
  }
  assert_eq(said, "a buffer alignment is at least one byte; 0 given")
}

///|
test "a plan says what it costs" {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32(ne=[4], data=Array::make(4, 1.0F))
  let x = ctx.input(a)
  let _ = ctx.silu(x)
  let plan = @plan.fresh.plan(graph=ctx.graph())
  assert_eq(Show::to_string(plan), "1 buffers, 16 bytes at peak")
}

///|
test "no passes is the ordinary case" {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32(ne=[2], data=[1.0F, 2.0F])
  let x = ctx.input(a)
  let _ = ctx.silu(x)
  let passes = @plan.Passes::none()
  assert_eq(passes.len(), 0)
  let graph = passes.run(graph=ctx.graph())
  assert_eq(graph.len(), 1)
}

///|
struct Renamer {
  name : String
}

///|
pub impl @plan.Pass for Renamer with fn name(self) {
  self.name
}

///|
pub impl @plan.Pass for Renamer with fn run(_self, graph~) {
  graph
}

///|
test "a pass runs over a graph and hands back a graph" {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32(ne=[2], data=[1.0F, 2.0F])
  let x = ctx.input(a)
  let _ = ctx.silu(x)
  let one : &@plan.Pass = Renamer::{ name: "renamer", }
  let passes = @plan.Passes::of(list=[one])
  assert_eq(passes.len(), 1)
  assert_eq(passes.run(graph=ctx.graph()).len(), 1)
}
