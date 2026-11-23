// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A rewrite of a graph: what a fusion or a layout change will be.
///
/// A pass reads a graph and returns a graph. The one it returns may share
/// values with the one it was given; what it may not do is change a value its
/// caller still holds.
pub(open) trait Pass {
  fn name(Self) -> String
  fn run(Self, graph~ : @graph.Graph) -> @graph.Graph
}

///|
/// The passes a build runs, in the order they were added.
///
/// Empty for now, and deliberately so: the seam exists before the passes do, so
/// adding the first one does not touch a caller.
pub struct Passes {
  list : Array[&Pass]
}

///|
/// No passes.
pub fn Passes::none() -> Passes {
  let list : Array[&Pass] = []
  { list, }
}

///|
/// These passes, in this order.
pub fn Passes::of(list~ : Array[&Pass]) -> Passes {
  { list, }
}

///|
/// Runs each pass over the result of the one before.
pub fn Passes::run(self : Passes, graph~ : @graph.Graph) -> @graph.Graph {
  let mut graph = graph
  for pass in self.list {
    graph = pass.run(graph~)
  }
  graph
}

///|
/// How many passes there are.
pub fn Passes::len(self : Passes) -> Int32 {
  self.list.length()
}
