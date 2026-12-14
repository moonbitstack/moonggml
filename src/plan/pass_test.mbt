// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Arena reuses dead buffers and keeps live intervals disjoint" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[16], data=Array::make(16, 1.0F)),
  )
  let h1 = ctx.silu(x)
  let h2 = ctx.gelu(h1)
  let h3 = ctx.relu(h2)
  let out = ctx.tanh(h3)
  let _ = ctx.output(out)

  let fresh_plan = @plan.fresh.plan(graph=ctx.graph())
  let arena_plan = @plan.arena.plan(graph=ctx.graph())
  assert_eq(arena_plan.has_arena(), true)
  assert_eq(arena_plan.verify_non_overlap(), true)
  assert_eq(arena_plan.total_slot_bytes(), 256)
  // Step i's input and output are both live at step i, so peak is 2 * 64 = 128 bytes.
  assert_eq(arena_plan.arena_bytes(), 128)
  assert_eq(arena_plan.arena_bytes() < fresh_plan.total_slot_bytes(), true)
}

///|
test "Arena aliases donated inputs in place and enforces max_bytes" {
  let ctx = @graph.Ctx::new()
  let x = ctx.donate(
    @tensor.Tensor::from_f32(ne=[8], data=Array::make(8, 2.0F), name="x"),
  )
  let y = ctx.scale(x, scale=3.0F)
  let _ = ctx.output(y)
  let plan = @plan.arena.plan(graph=ctx.graph())
  assert_eq(plan.slots()[0].aliased_from is Some(_), true)
  assert_eq(plan.arena_bytes(), 0)

  let tight = @plan.Arena::new(align=16, max_bytes=16)
  let ctx2 = @graph.Ctx::new()
  let a = ctx2.input(
    @tensor.Tensor::from_f32(ne=[16], data=Array::make(16, 1.0F)),
  )
  let _ = ctx2.output(ctx2.silu(a))
  let mut caught = false
  let _ = tight.plan_checked(graph=ctx2.graph()) catch {
    @tensor.Exceeded(limit~, got~, what~) => {
      caught = limit == 16 && got == 64 && what == "arena"
      @plan.Plan::new(slots=[])
    }
  }
  assert_eq(caught, true)
}

///|
test "verify_rewrite_rules proves all 6 algebraic laws via moonsmt" {
  let results = @plan.verify_rewrite_rules()
  assert_eq(results.length(), 6)
  for pair in results {
    assert_eq(pair.1, true)
  }
}

///|
test "RewritePass simplifies double transpose, double neg, scale(1), silu*mul -> swiglu, and CSE" {
  let ctx = @graph.Ctx::new()
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2], data=[1.0F, 2.0F, 3.0F, 4.0F]),
  )
  let g = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2], data=[0.5F, 0.5F, 0.5F, 0.5F]),
  )
  let t2 = ctx.transpose(ctx.transpose(x))
  let n2 = ctx.neg(ctx.neg(t2))
  let s1 = ctx.scale(n2, scale=1.0F)
  let s2 = ctx.scale(ctx.scale(s1, scale=2.0F), scale=3.0F)
  let sw = ctx.mul(ctx.silu(s2), g)
  let _ = ctx.output(sw)

  let passes = @plan.Passes::of(list=[@plan.rewrite])
  let rewritten = passes.run(graph=ctx.graph())
  assert_eq(rewritten.summary(), "scale -> swiglu")

  let ctx_cse = @graph.Ctx::new()
  let cx = ctx_cse.input(
    @tensor.Tensor::from_f32(ne=[4], data=[1.0F, 2.0F, 3.0F, 4.0F]),
  )
  let a = ctx_cse.silu(cx)
  let b = ctx_cse.silu(cx)
  let _ = ctx_cse.output(ctx_cse.add(a, b))
  let cse_out = passes.run(graph=ctx_cse.graph())
  assert_eq(cse_out.summary(), "silu -> add")
}

///|
test "FusePass lowers mul_mat(transpose(w), x), add(scale(x, s), bias), and mul(rms_norm(x), w)" {
  let ctx = @graph.Ctx::new()
  let w = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 4], data=Array::make(16, 0.25F)),
  )
  let x = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 4], data=Array::make(16, 1.0F)),
  )
  let bias = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 4], data=Array::make(16, 0.5F)),
  )
  let nw = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 4], data=Array::make(16, 1.0F)),
  )
  let mm = ctx.mul_mat(ctx.transpose(w), x)
  let fma = ctx.add(ctx.scale(mm, scale=2.0F), bias)
  let rm = ctx.mul(ctx.rms_norm(fma, eps=1.0e-5F), nw)
  let _ = ctx.output(rm)

  let fused = @plan.Passes::of(list=[@plan.fuse]).run(graph=ctx.graph())
  assert_eq(fused.len(), 3)
  assert_eq(
    fused.summary(),
    "fused_tile(fused_gemm) -> fused_tile(fused_fma) -> fused_tile(fused_rmsnorm)",
  )
}
