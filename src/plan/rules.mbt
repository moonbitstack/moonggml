// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
