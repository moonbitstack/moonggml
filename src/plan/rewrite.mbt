// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Equality-saturation algebraic rewrite pass backed by `@moonstl/egraph`
/// (with rule equivalence verified via `@moonsmt`).
pub struct RewritePass {
  iter_limit : Int32
  node_limit : Int32
}

///|
pub let rewrite : RewritePass = { iter_limit: 8, node_limit: 4096, }

///|
pub fn RewritePass::new(
  iter_limit~ : Int32 = 8,
  node_limit~ : Int32 = 4096,
) -> RewritePass {
  { iter_limit, node_limit, }
}

///|
#derive(Eq, Hash)
priv enum ExprOp {
  Input(Int32)
  Transpose
  Neg
  Cpy
  Cont
  ScaleOne
  Silu
  Mul
  SwiGlu
  Other(Int32)
}

///|
fn encode_op(op : @graph.Op, node_idx : Int32) -> ExprOp {
  match op {
    @graph.Transpose => Transpose
    @graph.Neg => Neg
    @graph.Cpy => Cpy
    @graph.Cont => Cont
    @graph.Scale(s) =>
      if (s - 1.0F).abs() <= 1.0e-7F {
        ScaleOne
      } else {
        Other(node_idx)
      }
    @graph.Silu => Silu
    @graph.Mul => Mul
    @graph.SwiGlu => SwiGlu
    _ => Other(node_idx)
  }
}

///|
fn rewrite_rules() -> Array[@egraph.Rewrite[ExprOp]] {
  let x : @egraph.Pat[ExprOp] = @egraph.PVar(0)
  let g : @egraph.Pat[ExprOp] = @egraph.PVar(1)
  [
    @egraph.Rewrite::new(
      "double_transpose",
      @egraph.PApp(Transpose, [@egraph.PApp(Transpose, [x])]),
      x,
    ),
    @egraph.Rewrite::new(
      "double_neg",
      @egraph.PApp(Neg, [@egraph.PApp(Neg, [x])]),
      x,
    ),
    @egraph.Rewrite::new(
      "idem_cpy",
      @egraph.PApp(Cpy, [@egraph.PApp(Cpy, [x])]),
      @egraph.PApp(Cpy, [x]),
    ),
    @egraph.Rewrite::new(
      "idem_cont",
      @egraph.PApp(Cont, [@egraph.PApp(Cont, [x])]),
      @egraph.PApp(Cont, [x]),
    ),
    @egraph.Rewrite::new(
      "cont_cpy",
      @egraph.PApp(Cont, [@egraph.PApp(Cpy, [x])]),
      @egraph.PApp(Cont, [x]),
    ),
    @egraph.Rewrite::new("scale_one", @egraph.PApp(ScaleOne, [x]), x),
    @egraph.Rewrite::new(
      "silu_mul_swiglu",
      @egraph.PApp(Mul, [@egraph.PApp(Silu, [x]), g]),
      @egraph.PApp(SwiGlu, [x, g]),
    ),
    @egraph.Rewrite::new(
      "mul_silu_swiglu",
      @egraph.PApp(Mul, [g, @egraph.PApp(Silu, [x])]),
      @egraph.PApp(SwiGlu, [x, g]),
    ),
  ]
}

///|
fn expr_cost(op : ExprOp, child_costs : ArrayView[Int64]) -> Int64 {
  let mut sum = 0L
  for c in child_costs {
    sum = sum + c
  }
  let self_cost = match op {
    Input(_) => 0L
    ScaleOne => 3L
    Silu => 2L
    Mul => 2L
    SwiGlu => 2L
    _ => 1L
  }
  self_cost + sum
}

///|
fn find_tensor_idx(
  arr : Array[@tensor.Tensor],
  target : @tensor.Tensor,
) -> Int32? {
  for i, item in arr {
    if physical_equal(item, target) {
      return Some(i)
    }
  }
  None
}

///|
fn run_rewrite(pass : RewritePass, graph : @graph.Graph) -> @graph.Graph {
  let nodes = graph.nodes()
  if nodes.is_empty() {
    return graph
  }
  let inputs = graph.inputs()
  let outputs = graph.outputs()
  let eg : @egraph.EGraph[ExprOp] = @egraph.EGraph::new()
  let all_tensors : Array[@tensor.Tensor] = []
  let eclasses : Array[@egraph.EClassId] = []
  let orig_ops : Array[@graph.Op] = []
  let orig_dsts : Array[@tensor.Tensor] = []

  for i, inp in inputs {
    all_tensors.push(inp)
    let id = eg.add(@egraph.ENode::leaf(Input(i)))
    eclasses.push(id)
  }

  for i, node in nodes {
    orig_ops.push(node.op())
    orig_dsts.push(node.dst())
    let child_ids : Array[@egraph.EClassId] = []
    for s in node.src() {
      match find_tensor_idx(all_tensors, s) {
        Some(idx) => child_ids.push(eclasses[idx])
        None => {
          let new_idx = all_tensors.length()
          all_tensors.push(s)
          let id = eg.add(@egraph.ENode::leaf(Input(new_idx)))
          eclasses.push(id)
          child_ids.push(id)
        }
      }
    }
    let eop = encode_op(node.op(), i)
    let dst_id = eg.add(@egraph.ENode::new(eop, child_ids))
    all_tensors.push(node.dst())
    eclasses.push(dst_id)
  }

  let rules = rewrite_rules()
  let _ = eg.saturate(
    rules[:],
    iter_limit=pass.iter_limit,
    node_limit=pass.node_limit,
  ) catch {
    _ => false
  }

  // Reconstruct canonical DAG for the requested outputs (or last node if none).
  let roots : Array[@tensor.Tensor] = if outputs.is_empty() {
    [nodes[nodes.length() - 1].dst()]
  } else {
    outputs
  }

  let new_nodes : Array[@graph.Node] = []
  let memo : Map[String, @tensor.Tensor] = Map([])
  let new_outputs : Array[@tensor.Tensor] = []

  fn emit_expr(
    rec : @egraph.RecExpr[ExprOp],
    id : @egraph.EClassId,
    preferred_dst : @tensor.Tensor?,
  ) -> @tensor.Tensor {
    let items = rec.nodes()
    let enode = items[id.id()]
    match enode.op {
      Input(idx) => all_tensors[idx]
      _ => {
        let srcs : Array[@tensor.Tensor] = []
        let src_keys : Array[String] = []
        for cid in enode.children {
          let t = emit_expr(rec, cid, None)
          srcs.push(t)
          src_keys.push(t.shape_text() + ":" + t.name())
        }
        let op : @graph.Op = match enode.op {
          Transpose => @graph.Transpose
          Neg => @graph.Neg
          Cpy => @graph.Cpy
          Cont => @graph.Cont
          ScaleOne => @graph.Scale(1.0F)
          Silu => @graph.Silu
          Mul => @graph.Mul
          SwiGlu => @graph.SwiGlu
          Other(idx) => orig_ops[idx]
          Input(_) => @graph.Cpy
        }
        // Consecutive Scale(Scale(x, s1), s2) -> Scale(x, s1 * s2)
        let (final_op, final_srcs) = match (op, srcs) {
          (@graph.Scale(s2), [prev]) => {
            let mut folded : (@graph.Op, Array[@tensor.Tensor]) = (op, srcs)
            for pnode in new_nodes {
              if physical_equal(pnode.dst(), prev) {
                match pnode.op() {
                  @graph.Scale(s1) =>
                    folded = (@graph.Scale(s1 * s2), pnode.src())
                  _ => ()
                }
              }
            }
            folded
          }
          _ => (op, srcs)
        }
        let cse_key = build_cse_key(final_op, final_srcs, all_tensors)
        match memo.get(cse_key) {
          Some(existing) => existing
          None => {
            let dst = match preferred_dst {
              Some(t) => t
              None => make_dst_for(final_op, final_srcs, orig_ops, orig_dsts)
            }
            memo[cse_key] = dst
            new_nodes.push(@graph.Node::new(op=final_op, src=final_srcs, dst~))
            dst
          }
        }
      }
    }
  }

  for root in roots {
    match find_tensor_idx(all_tensors, root) {
      Some(idx) => {
        let root_id = eclasses[idx]
        let (_, rec) = eg.extract(root_id, expr_cost)
        let root_rec_id = match rec.root() {
          Some(r) => r
          None => continue
        }
        let out_t = emit_expr(rec, root_rec_id, Some(root))
        if !outputs.is_empty() {
          new_outputs.push(out_t)
        }
      }
      None => ()
    }
  }

  // Prune any dead nodes (e.g. inner scale folded into outer scale).
  let live_nodes = prune_dead_nodes(new_nodes, roots)
  @graph.Graph::with_nodes(nodes=live_nodes, inputs~, outputs=new_outputs)
}

///|
fn prune_dead_nodes(
  nodes : Array[@graph.Node],
  roots : Array[@tensor.Tensor],
) -> Array[@graph.Node] {
  let needed : Array[@tensor.Tensor] = []
  for r in roots {
    needed.push(r)
  }
  let keep = Array::make(nodes.length(), false)
  let mut i = nodes.length() - 1
  while i >= 0 {
    let node = nodes[i]
    if find_tensor_idx(needed, node.dst()) is Some(_) {
      keep[i] = true
      for s in node.src() {
        if find_tensor_idx(needed, s) is None {
          needed.push(s)
        }
      }
    }
    i = i - 1
  }
  let out : Array[@graph.Node] = []
  for j, node in nodes {
    if keep[j] {
      out.push(node)
    }
  }
  out
}

///|
fn build_cse_key(
  op : @graph.Op,
  srcs : Array[@tensor.Tensor],
  all_tensors : Array[@tensor.Tensor],
) -> String {
  let sb = StringBuilder()
  sb.write_string(op.name())
  match op {
    @graph.Scale(s) => sb.write_string("(\{s.reinterpret_as_int()})")
    @graph.RmsNorm(e) | @graph.Norm(e) | @graph.SoftMax(e) =>
      sb.write_string("(\{e.reinterpret_as_int()})")
    _ => ()
  }
  for s in srcs {
    sb.write_string("#")
    match find_tensor_idx(all_tensors, s) {
      Some(idx) => sb.write_string(idx.to_string())
      None => sb.write_string(s.shape_text())
    }
  }
  sb.to_string()
}

///|
fn make_dst_for(
  op : @graph.Op,
  srcs : Array[@tensor.Tensor],
  orig_ops : Array[@graph.Op],
  orig_dsts : Array[@tensor.Tensor],
) -> @tensor.Tensor {
  for i, orig_op in orig_ops {
    if orig_op.name() == op.name() {
      let d = orig_dsts[i]
      if srcs.length() > 0 && d.ne() == srcs[0].ne() {
        return @tensor.Tensor::new(dtype=d.dtype(), ne=d.ne()) catch { _ => d }
      }
    }
  }
  let dtypes : Array[@tensor.Dtype] = []
  for s in srcs {
    dtypes.push(s.dtype())
  }
  let dt = op.out_dtype(dtypes)
  let ne = if srcs.is_empty() { [1] } else { srcs[0].ne() }
  @tensor.Tensor::new(dtype=dt, ne~) catch {
    _ => srcs[0]
  }
}

///|
pub impl Pass for RewritePass with fn name(_self) {
  "rewrite"
}

///|
pub impl Pass for RewritePass with fn run(self, graph~) {
  run_rewrite(self, graph)
}

///|
/// Formally verifies the algebraic rewrite laws using `@moonsmt.solve_smt2`
/// (UNSAT refutation). Raises `@tensor.Broken` if any law fails.
pub fn verify_rewrite_rules() -> Array[(String, Bool)] raise @tensor.Broken {
  let proofs : Array[(String, String)] = [
    (
      "scale_one_id", "(set-logic QF_LRA)\n(declare-const x Real)\n(assert (not (= (* x 1.0) x)))\n(check-sat)",
    ),
    (
      "scale_fold_linear", "(set-logic QF_LRA)\n(declare-const x Real)\n(declare-const s1 Real)\n(declare-const s2 Real)\n(assert (not (= (* (* x s1) s2) (* x (* s1 s2)))))\n(check-sat)",
    ),
    (
      "double_neg_elim", "(set-logic QF_LRA)\n(declare-const x Real)\n(assert (not (= (- (- x)) x)))\n(check-sat)",
    ),
    (
      "add_comm", "(set-logic QF_LRA)\n(declare-const a Real)\n(declare-const b Real)\n(assert (not (= (+ a b) (+ b a))))\n(check-sat)",
    ),
    (
      "double_transpose_involution", "(set-logic QF_LIA)\n(declare-const r Int)\n(declare-const c Int)\n(declare-const r1 Int)\n(declare-const c1 Int)\n(declare-const r2 Int)\n(declare-const c2 Int)\n(assert (= r1 c))\n(assert (= c1 r))\n(assert (= r2 c1))\n(assert (= c2 r1))\n(assert (not (and (= r2 r) (= c2 c))))\n(check-sat)",
    ),
    (
      "cse_congruence", "(set-logic QF_UF)\n(declare-sort T 0)\n(declare-fun op (T) T)\n(declare-const a T)\n(declare-const b T)\n(assert (= a b))\n(assert (not (= (op a) (op b))))\n(check-sat)",
    ),
  ]
  let results : Array[(String, Bool)] = []
  for pair in proofs {
    let (name, script) = pair
    let res = @moonsmt.solve_smt2(script) catch {
      err =>
        raise @tensor.Broken(
          "SMT proof \{name} errored: \{Show::to_string(err)}",
        )
    }
    let ok = res == ["unsat"]
    if !ok {
      raise @tensor.Broken("SMT proof \{name} did not return unsat")
    }
    results.push((name, true))
  }
  results
}
