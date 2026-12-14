// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Static lifetime-interval `[first..last]` Arena memory planner with best-fit
/// free-list reuse and `Donate` in-place buffer aliasing.
pub struct Arena {
  align : Int32
  max_bytes : Int32?
}

///|
/// Default Arena planner with 16-byte vector alignment and no byte cap.
pub let arena : Arena = { align: 16, max_bytes: None, }

///|
pub fn Arena::new(
  align~ : Int32 = 16,
  max_bytes? : Int32,
) -> Arena raise @tensor.Refused {
  if align < 1 {
    raise @tensor.Refused(
      "a buffer alignment is at least one byte; \{align} given",
    )
  }
  match max_bytes {
    Some(limit) =>
      if limit < 0 {
        raise @tensor.Refused("arena max_bytes must be >= 0; \{limit} given")
      }
    None => ()
  }
  { align, max_bytes, }
}

///|
fn last_consumer(
  tensor : @tensor.Tensor,
  after : Int32,
  nodes : Array[@graph.Node],
  outputs : Array[@tensor.Tensor],
) -> Int32 {
  let mut last = after
  for j in (after + 1)..<nodes.length() {
    for src in nodes[j].src() {
      if physical_equal(src, tensor) {
        last = j
      }
    }
  }
  for out in outputs {
    if physical_equal(out, tensor) {
      last = nodes.length() - 1
    }
  }
  last
}

///|
fn has_later_use(
  tensor : @tensor.Tensor,
  after : Int32,
  nodes : Array[@graph.Node],
  outputs : Array[@tensor.Tensor],
) -> Bool {
  for out in outputs {
    if physical_equal(out, tensor) {
      return true
    }
  }
  for j in (after + 1)..<nodes.length() {
    for src in nodes[j].src() {
      if physical_equal(src, tensor) {
        return true
      }
    }
  }
  false
}

///|
fn can_donate_inplace(
  op : @graph.Op,
  src0 : @tensor.Tensor,
  dst : @tensor.Tensor,
  step : Int32,
  nodes : Array[@graph.Node],
  outputs : Array[@tensor.Tensor],
  already_donated : Array[@tensor.Tensor],
) -> Bool {
  if !src0.is_donated() {
    return false
  }
  match op {
    @graph.Add
    | @graph.Sub
    | @graph.Mul
    | @graph.Div
    | @graph.Scale(_)
    | @graph.Relu
    | @graph.Exp
    | @graph.Log
    | @graph.Tanh
    | @graph.Neg
    | @graph.Sqrt
    | @graph.Silu
    | @graph.Gelu
    | @graph.RmsNorm(_)
    | @graph.Norm(_)
    | @graph.SoftMax(_) => ()
    _ => return false
  }
  if src0.dtype() != dst.dtype() || src0.byte_len() != dst.byte_len() {
    return false
  }
  for used in already_donated {
    if physical_equal(used, src0) {
      return false
    }
  }
  !has_later_use(src0, step, nodes, outputs)
}

///|
priv struct FreeBlock {
  offset : Int32
  size : Int32
}

///|
priv struct ActiveBlock {
  last : Int32
  offset : Int32
  size : Int32
}

///|
fn insert_and_coalesce(free : Array[FreeBlock], block : FreeBlock) -> Unit {
  free.push(block)
  free.sort_by(fn(a, b) { a.offset.compare(b.offset) })
  let merged : Array[FreeBlock] = []
  for blk in free {
    if merged.is_empty() {
      merged.push(blk)
    } else {
      let top = merged[merged.length() - 1]
      if top.offset + top.size == blk.offset {
        merged[merged.length() - 1] = {
          offset: top.offset,
          size: top.size + blk.size,
        }
      } else {
        merged.push(blk)
      }
    }
  }
  free.clear()
  for blk in merged {
    free.push(blk)
  }
}

///|
fn plan_arena(planner : Arena, graph : @graph.Graph) -> Plan {
  let nodes = graph.nodes()
  let outputs = graph.outputs()
  let slots : Array[Slot] = []
  let active : Array[ActiveBlock] = []
  let free : Array[FreeBlock] = []
  let donated_srcs : Array[@tensor.Tensor] = []
  let mut arena_end = 0

  for i, node in nodes {
    // Release blocks whose last consumer finished strictly before step `i`.
    let kept : Array[ActiveBlock] = []
    for act in active {
      if act.last < i {
        insert_and_coalesce(free, { offset: act.offset, size: act.size, })
      } else {
        kept.push(act)
      }
    }
    active.clear()
    for act in kept {
      active.push(act)
    }

    let dst = node.dst()
    let last = last_consumer(dst, i, nodes, outputs)
    let src = node.src()
    if !src.is_empty() &&
      can_donate_inplace(
        node.op(),
        src[0],
        dst,
        i,
        nodes,
        outputs,
        donated_srcs,
      ) {
      donated_srcs.push(src[0])
      slots.push(
        Slot::new(
          tensor=dst,
          bytes=0,
          first=i,
          last~,
          offset=0,
          aliased_from=src[0],
        ),
      )
      continue
    }

    let need = round_up(dst.byte_len(), planner.align)
    // Best-fit free block selection.
    let mut best_idx = -1
    let mut best_size = 0
    for idx, blk in free {
      if blk.size >= need && (best_idx == -1 || blk.size < best_size) {
        best_idx = idx
        best_size = blk.size
      }
    }
    let offset = if best_idx >= 0 {
      let blk = free[best_idx]
      ignore(free.remove(best_idx))
      if blk.size > need {
        insert_and_coalesce(free, {
          offset: blk.offset + need,
          size: blk.size - need,
        })
      }
      blk.offset
    } else {
      let off = arena_end
      arena_end = arena_end + need
      off
    }
    active.push({ last, offset, size: need, })
    slots.push(Slot::new(tensor=dst, bytes=need, first=i, last~, offset~))
  }
  Plan::with_arena(slots~, arena_bytes=arena_end)
}

///|
/// Plans `graph` into a single reusable arena slab, checking `max_bytes` if set.
pub fn Arena::plan_checked(
  self : Arena,
  graph~ : @graph.Graph,
) -> Plan raise @tensor.Exceeded {
  let plan = plan_arena(self, graph)
  match self.max_bytes {
    Some(limit) =>
      if plan.arena_bytes() > limit {
        raise @tensor.Exceeded(limit~, got=plan.arena_bytes(), what="arena")
      }
    None => ()
  }
  plan
}

///|
pub fn Arena::plan(self : Arena, graph~ : @graph.Graph) -> Plan {
  plan_arena(self, graph)
}

///|
pub impl Planner for Arena with fn plan(self, graph~) {
  plan_arena(self, graph)
}
