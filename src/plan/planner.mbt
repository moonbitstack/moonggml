// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Decides where each intermediate value lives.
///
/// A planner only reads the graph: every buffer it names is a value the graph
/// writes, and the schedule is what turns the plan into memory.
pub(open) trait Planner {
  fn plan(Self, graph~ : @graph.Graph) -> Plan
}

///|
/// One buffer per value the graph writes, kept from the step that writes it to
/// the step that reads it last.
///
/// This is the planner of this segment: enough to run a graph, and it reports
/// what a schedule without reuse costs, so a planner that reuses buffers has
/// something to be measured against.
///
/// Each buffer is padded to `align` bytes, because a backend that hands out
/// aligned storage reads it faster and a plan is where that is decided.
pub struct Fresh {
  align : Int32
}

///|
/// Buffers padded to sixteen bytes, the alignment the backends this library
/// targets want for a vector load.
pub let fresh : Fresh = { align: 16, }

///|
/// Buffers padded to `align` bytes.
pub fn Fresh::new(align~ : Int32 = 16) -> Fresh raise @tensor.Refused {
  if align < 1 {
    raise @tensor.Refused(
      "a buffer alignment is at least one byte; \{align} given",
    )
  }
  { align, }
}

///|
fn round_up(value : Int32, align : Int32) -> Int32 {
  (value + align - 1) / align * align
}

///|
fn plan_fresh(planner : Fresh, graph : @graph.Graph) -> Plan {
  let nodes = graph.nodes()
  let outputs = graph.outputs()
  let slots = []
  for i, node in nodes {
    let dst = node.dst()
    let mut last = i
    for j in (i + 1)..<nodes.length() {
      for src in nodes[j].src() {
        if physical_equal(src, dst) {
          last = j
        }
      }
    }
    for out in outputs {
      if physical_equal(out, dst) {
        last = nodes.length() - 1
      }
    }
    slots.push(
      Slot::new(
        tensor=dst,
        bytes=round_up(dst.byte_len(), planner.align),
        first=i,
        last~,
      ),
    )
  }
  Plan::new(slots~)
}

///|
/// The plan for `graph`.
pub fn Fresh::plan(self : Fresh, graph~ : @graph.Graph) -> Plan {
  plan_fresh(self, graph)
}

///|
pub impl Planner for Fresh with fn plan(self, graph~) {
  plan_fresh(self, graph)
}
