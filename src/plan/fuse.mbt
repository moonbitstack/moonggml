// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Three-layer `@moonknob`-arbitrated configuration for `FusePass`.
#derive(Eq)
pub(all) struct PlanConfig {
  tile_block : Int32
  staged : Bool
  lower_elementwise : Bool
}

///|
pub let default_plan_config : PlanConfig = {
  tile_block: 64,
  staged: false,
  lower_elementwise: false,
}

///|
/// Resolves `PlanConfig` using `@moonknob.Merge` (`Preset < Config < Flat`).
#callsite(autofill(loc))
pub fn PlanConfig::resolve(
  config? : PlanConfig,
  tile_block? : Int32,
  staged? : Bool,
  lower_elementwise? : Bool,
  wins~ : @moonknob.Wins = @moonknob.Extra,
  loc~ : SourceLoc,
) -> PlanConfig {
  ignore(loc)
  let m = @moonknob.Merge::new(wins)
  let base = match config {
    Some(c) => c
    None => default_plan_config
  }
  {
    tile_block: m.pick("tile_block", base.tile_block, tile_block),
    staged: m.pick("staged", base.staged, staged),
    lower_elementwise: m.pick(
      "lower_elementwise",
      base.lower_elementwise,
      lower_elementwise,
    ),
  }
}

///|
/// Operator fusion pass lowering elementwise/matmul/rmsnorm patterns into
/// `@moontile` tiled kernel specifications (`@graph.Op::FusedTile`).
pub struct FusePass {
  tile_block : Int32
  staged : Bool
  lower_elementwise : Bool
}

///|
pub let fuse : FusePass = {
  tile_block: 64,
  staged: false,
  lower_elementwise: false,
}

///|
pub fn FusePass::new(
  tile_block~ : Int32 = 64,
  staged~ : Bool = false,
  lower_elementwise~ : Bool = false,
) -> FusePass {
  { tile_block, staged, lower_elementwise, }
}

///|
pub fn FusePass::from_config(config : PlanConfig) -> FusePass {
  {
    tile_block: config.tile_block,
    staged: config.staged,
    lower_elementwise: config.lower_elementwise,
  }
}

///|
fn count_consumers(
  nodes : Array[@graph.Node],
  outputs : Array[@tensor.Tensor],
  target : @tensor.Tensor,
) -> Int32 {
  let mut count = 0
  for node in nodes {
    for s in node.src() {
      if physical_equal(s, target) {
        count = count + 1
      }
    }
  }
  for out in outputs {
    if physical_equal(out, target) {
      count = count + 1
    }
  }
  count
}

///|
fn find_producer(nodes : Array[@graph.Node], target : @tensor.Tensor) -> Int32? {
  for i, node in nodes {
    if physical_equal(node.dst(), target) {
      return Some(i)
    }
  }
  None
}

///|
fn constant_scalar_f32(t : @tensor.Tensor) -> Float? {
  if t.dtype() != @tensor.F32 {
    return None
  }
  let vals = t.to_f32() catch { _ => return None }
  if vals.is_empty() {
    return None
  }
  let v0 = vals[0]
  for v in vals {
    if (v - v0).abs() > 1.0e-7F {
      return None
    }
  }
  Some(v0)
}

///|
fn uniform_row_weight(t : @tensor.Tensor, cols : Int32) -> @tensor.Tensor? {
  if t.dtype() != @tensor.F32 || t.dim(0) != cols {
    return None
  }
  let vals = t.to_f32() catch { _ => return None }
  let rows = vals.length() / cols
  if rows <= 1 {
    return Some(t)
  }
  for r in 1..<rows {
    for c in 0..<cols {
      if (vals[r * cols + c] - vals[c]).abs() > 1.0e-7F {
        return None
      }
    }
  }
  Some(@tensor.Tensor::from_f32(ne=[cols], data=vals[:cols].to_owned())) catch {
    _ => None
  }
}

///|
fn choose_tile(dim : Int32) -> Int32 {
  if dim >= 16 && dim % 16 == 0 {
    16
  } else if dim >= 8 && dim % 8 == 0 {
    8
  } else if dim >= 4 && dim % 4 == 0 {
    4
  } else {
    1
  }
}

///|
fn run_fuse(pass : FusePass, graph : @graph.Graph) -> @graph.Graph {
  let nodes = graph.nodes()
  if nodes.is_empty() {
    return graph
  }
  let outputs = graph.outputs()
  let consumed = Array::make(nodes.length(), false)
  let new_nodes : Array[@graph.Node] = []

  // First scan to identify fused patterns and mark skipped intermediate nodes.
  let replacements : Array[@graph.Node?] = Array::make(nodes.length(), None)

  for i, node in nodes {
    match node.op() {
      @graph.MulMat => {
        let src = node.src()
        let a = src[0]
        let b = src[1]
        if a.dtype() == @tensor.F32 &&
          b.dtype() == @tensor.F32 &&
          b.ndim() == 2 &&
          count_consumers(nodes, outputs, a) == 1 {
          match find_producer(nodes, a) {
            Some(pidx) =>
              match nodes[pidx].op() {
                @graph.Transpose => {
                  let w = nodes[pidx].src()[0]
                  if w.dtype() == @tensor.F32 && w.ndim() == 2 {
                    let m = b.dim(1)
                    let n = w.dim(0)
                    let k = w.dim(1)
                    let bm = choose_tile(m)
                    let bn = choose_tile(n)
                    let spec = @moontile.gemm_spec(
                      "fused_gemm",
                      m~,
                      n~,
                      k~,
                      block_m=bm,
                      block_n=bn,
                      staged=pass.staged,
                    )
                    consumed[pidx] = true
                    replacements[i] = Some(
                      @graph.Node::new(
                        op=@graph.FusedTile(spec),
                        src=[b, w],
                        dst=node.dst(),
                      ),
                    )
                  }
                }
                _ => ()
              }
            None => ()
          }
        }
      }
      @graph.Add => {
        let src = node.src()
        let lhs = src[0]
        let rhs = src[1]
        match (find_producer(nodes, lhs), constant_scalar_f32(rhs)) {
          (Some(pidx), Some(bias)) =>
            if count_consumers(nodes, outputs, lhs) == 1 {
              match nodes[pidx].op() {
                @graph.Scale(s) => {
                  let x = nodes[pidx].src()[0]
                  let spec = @moontile.elementwise_spec(
                    "fused_fma",
                    @kernel.Fma(s.to_double(), bias.to_double()),
                    x.n_elements(),
                    block=pass.tile_block,
                    staged=pass.staged,
                  )
                  consumed[pidx] = true
                  replacements[i] = Some(
                    @graph.Node::new(
                      op=@graph.FusedTile(spec),
                      src=[x],
                      dst=node.dst(),
                    ),
                  )
                }
                _ => ()
              }
            }
          _ => ()
        }
      }
      @graph.Mul => {
        let src = node.src()
        let lhs = src[0]
        let rhs = src[1]
        match find_producer(nodes, lhs) {
          Some(pidx) =>
            if count_consumers(nodes, outputs, lhs) == 1 {
              match nodes[pidx].op() {
                @graph.RmsNorm(eps) => {
                  let x = nodes[pidx].src()[0]
                  if x.dtype() == @tensor.F32 && x.ndim() == 2 {
                    let cols = x.dim(0)
                    let rows = x.dim(1)
                    match uniform_row_weight(rhs, cols) {
                      Some(w_row) => {
                        let spec = @moontile.rmsnorm_spec(
                          "fused_rmsnorm",
                          rows~,
                          cols~,
                          eps=eps.to_double(),
                          staged=pass.staged,
                        )
                        consumed[pidx] = true
                        replacements[i] = Some(
                          @graph.Node::new(
                            op=@graph.FusedTile(spec),
                            src=[x, w_row],
                            dst=node.dst(),
                          ),
                        )
                      }
                      None => ()
                    }
                  }
                }
                _ => ()
              }
            }
          None => ()
        }
      }
      _ => ()
    }
  }

  for i, node in nodes {
    if consumed[i] {
      continue
    }
    match replacements[i] {
      Some(rep) => new_nodes.push(rep)
      None =>
        if pass.lower_elementwise {
          let lowered = match node.op() {
            @graph.Add => Some(@kernel.ElemOp::Add)
            @graph.Sub => Some(@kernel.Sub)
            @graph.Mul => Some(@kernel.Mul)
            @graph.Div => Some(@kernel.Div)
            @graph.Relu => Some(@kernel.Relu)
            @graph.Scale(s) => Some(@kernel.Scale(s.to_double()))
            _ => None
          }
          match lowered {
            Some(eop) => {
              let spec = @moontile.elementwise_spec(
                "tile_" + node.op().name(),
                eop,
                node.dst().n_elements(),
                block=pass.tile_block,
                staged=pass.staged,
              )
              new_nodes.push(
                @graph.Node::new(
                  op=@graph.FusedTile(spec),
                  src=node.src(),
                  dst=node.dst(),
                ),
              )
            }
            None => new_nodes.push(node)
          }
        } else {
          new_nodes.push(node)
        }
    }
  }

  @graph.Graph::with_nodes(nodes=new_nodes, inputs=graph.inputs(), outputs~)
}

///|
pub impl Pass for FusePass with fn name(_self) {
  "fuse"
}

///|
pub impl Pass for FusePass with fn run(self, graph~) {
  run_fuse(self, graph)
}
