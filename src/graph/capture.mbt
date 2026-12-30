// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Frozen static graph snapshot ready for repeated zero-rebuild execution.
pub struct Captured {
  graph : Graph
  node_count : Int32
  input_count : Int32
  output_count : Int32
}

///|
/// Freezes `graph` into a `Captured` descriptor.
pub fn Captured::of(graph : Graph) -> Captured {
  {
    graph,
    node_count: graph.nodes.length(),
    input_count: graph.inputs.length(),
    output_count: graph.outputs.length(),
  }
}

///|
/// Underlying frozen graph.
pub fn Captured::graph(self : Captured) -> Graph {
  self.graph
}

///|
/// Number of captured operator nodes.
pub fn Captured::node_count(self : Captured) -> Int32 {
  self.node_count
}

///|
/// Number of captured graph inputs.
pub fn Captured::input_count(self : Captured) -> Int32 {
  self.input_count
}

///|
/// Number of captured graph outputs.
pub fn Captured::output_count(self : Captured) -> Int32 {
  self.output_count
}
