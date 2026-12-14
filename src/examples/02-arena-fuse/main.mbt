// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
#coverage.skip
fn main raise {
  // 1. Verify algebraic rewrite laws with @moonsmt
  let proofs = @plan.verify_rewrite_rules()
  println("smt rewrite laws verified: \{proofs.length()}/\{proofs.length()}")

  // 2. N-D strided views + Donate in-place aliasing + RewritePass + FusePass
  let ctx = @graph.Ctx::new()
  let w = ctx.input(
    @tensor.Tensor::from_f32(ne=[4, 4], data=Array::make(16, 0.25F), name="w"),
  )
  let x = ctx.donate(
    @tensor.Tensor::from_f32(ne=[4, 4], data=Array::make(16, 1.0F), name="x"),
  )
  let view = x.slice_view(starts=[0, 0], sizes=[2, 2])
  println(
    "zero-copy view shape: \{view.shape_text()}, aliases x: \{view.aliases(x)}",
  )

  // Build graph with redundant double transpose + double neg + silu*mul
  let mm = ctx.mul_mat(ctx.transpose(ctx.transpose(ctx.transpose(w))), x)
  let out = ctx.output(ctx.neg(ctx.neg(ctx.relu(mm))))

  let passes = @plan.Passes::of(list=[@plan.rewrite, @plan.fuse])
  let rewritten = passes.run(graph=ctx.graph())
  println("original ops:  \{ctx.graph().summary()}")
  println("rewritten ops: \{rewritten.summary()}")

  // 3. Compare Fresh vs Arena peak/slab bytes
  let fresh_plan = @plan.fresh.plan(graph=rewritten)
  let arena_plan = @plan.arena.plan(graph=rewritten)
  println(
    "fresh total: \{fresh_plan.total_slot_bytes()} B | arena slab: \{arena_plan.arena_bytes()} B (disjoint=\{arena_plan.verify_non_overlap()})",
  )

  let cpu : &@backend.Backend = @cpu.cpu
  let sched = @sched.Sched::arena(backends=[cpu])
  sched.compute(graph=rewritten)
  println("first output element: \{out.to_f32()[0]}")

  // 4. DeviceMesh sharding plan
  let mesh = @mesh.DeviceMesh::new(axes=["dp", "tp"], shape=[2, 2])
  let steps = @mesh.plan_reshard(
    mesh~,
    src=@mesh.Partial(op=@mpi.Sum, mesh_axis=1),
    dst=@mesh.Replicated,
    rank=1,
  )
  println(
    "mesh world=\{mesh.world_size()}, reshard steps=\{steps.length()}, group_size=\{steps[0].group_ranks.length()}",
  )
}
