// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// One step of a graph.
pub struct Node {
  op : Op
  src : Array[@tensor.Tensor]
  dst : @tensor.Tensor
}

///|
pub fn Node::new(
  op~ : Op,
  src~ : Array[@tensor.Tensor],
  dst~ : @tensor.Tensor,
) -> Node {
  { op, src, dst, }
}

///|
pub fn Node::op(self : Node) -> Op {
  self.op
}

///|
/// The values the step reads, in the order the operation names them.
pub fn Node::src(self : Node) -> Array[@tensor.Tensor] {
  self.src.copy()
}

///|
/// The value the step writes.
pub fn Node::dst(self : Node) -> @tensor.Tensor {
  self.dst
}

///|
/// A graph: steps in the order they were built, which is an order that satisfies
/// every dependency, plus the values that come from outside and the ones a
/// caller asked for.
pub struct Graph {
  nodes : Array[Node]
  inputs : Array[@tensor.Tensor]
  outputs : Array[@tensor.Tensor]
}

///|
pub fn Graph::new() -> Graph {
  { nodes: [], inputs: [], outputs: [], }
}

///|
/// Reconstructs a `Graph` from rewritten nodes, inputs and outputs.
pub fn Graph::with_nodes(
  nodes~ : Array[Node],
  inputs~ : Array[@tensor.Tensor],
  outputs~ : Array[@tensor.Tensor],
) -> Graph {
  { nodes, inputs, outputs, }
}

///|
/// How many steps the graph has.
pub fn Graph::len(self : Graph) -> Int32 {
  self.nodes.length()
}

///|
/// The step at `index`.
#alias("_[_]")
pub fn Graph::node(self : Graph, index : Int32) -> Node raise @tensor.Refused {
  if index < 0 || index >= self.nodes.length() {
    raise @tensor.Refused(
      "the graph has \{self.nodes.length()} steps; \{index} is not one",
    )
  }
  self.nodes[index]
}

///|
/// Iterates over all nodes in topological build order.
pub fn Graph::iter(self : Graph) -> Iter[Node] {
  self.nodes.iter()
}

///|
/// Every step, in order.
pub fn Graph::nodes(self : Graph) -> Array[Node] {
  self.nodes.copy()
}

///|
/// The values the graph reads from outside.
pub fn Graph::inputs(self : Graph) -> Array[@tensor.Tensor] {
  self.inputs.copy()
}

///|
/// The values the caller asked to keep.
pub fn Graph::outputs(self : Graph) -> Array[@tensor.Tensor] {
  self.outputs.copy()
}

///|
/// The steps as one line, for a log: `mul_mat -> rms_norm -> silu`.
pub fn Graph::summary(self : Graph) -> String {
  let parts = []
  for node in self.nodes {
    parts.push(node.op.name())
  }
  parts.join(" -> ")
}
