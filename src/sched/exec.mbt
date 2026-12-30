// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Pre-compiled, zero-reallocation execution plan over a static graph.
///
/// Compilation runs memory planning and backend slicing once upfront; each
/// steady-state `step()` replays the frozen slices in place with zero new
/// `Arena` or slice allocations.
pub struct ExecutableGraph {
  graph : @graph.Graph
  sched : Sched
  plan : @plan.Plan
  slices : Array[@backend.Slice]
  mut step_count : Int64
}

///|
/// Compiles `graph` onto `sched`: reserves storage once and freezes slices.
pub fn ExecutableGraph::compile(
  sched~ : Sched,
  graph~ : @graph.Graph,
) -> ExecutableGraph raise @tensor.Refused {
  let plan = sched.reserve(graph~)
  let slices = sched.split(graph~)
  { graph, sched, plan, slices, step_count: 0L, }
}

///|
/// Replays the frozen slices against the already-bound tensor storages.
pub fn ExecutableGraph::step(
  self : ExecutableGraph,
) -> Unit raise @tensor.Refused {
  for slice in self.slices {
    if self.sched.backends.length() > 1 {
      self.sched.bridge_slice_inputs(self.graph, slice)
    }
    slice.backend().compute(self.graph, slice)
  }
  self.step_count = self.step_count + 1L
}

///|
/// Number of `step()` replays executed since compilation.
pub fn ExecutableGraph::step_count(self : ExecutableGraph) -> Int64 {
  self.step_count
}

///|
/// Frozen memory plan computed at compile time.
pub fn ExecutableGraph::plan(self : ExecutableGraph) -> @plan.Plan {
  self.plan
}

///|
/// Frozen backend slices computed at compile time.
pub fn ExecutableGraph::slices(self : ExecutableGraph) -> Array[@backend.Slice] {
  self.slices.copy()
}

///|
/// Underlying compiled graph.
pub fn ExecutableGraph::graph(self : ExecutableGraph) -> @graph.Graph {
  self.graph
}
