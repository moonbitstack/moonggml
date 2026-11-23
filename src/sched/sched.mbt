// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Which backend a value was asked to live on.
struct Placement {
  tensor : @tensor.Tensor
  mut backend : Int32
}

///|
/// Runs a graph.
///
/// The schedule answers three questions: where each value lives, which backend
/// runs which step, and in what order the slices run. With one backend the last
/// two answers are trivial — the whole graph is one slice — but a caller that
/// adds a second backend only has to add it to the list.
pub struct Sched {
  backends : Array[&@backend.Backend]
  planner : &@plan.Planner
  mut plan : @plan.Plan?
  placements : Array[Placement]
}

///|
/// A schedule over these backends, planned by `planner`.
pub fn Sched::new(
  backends~ : Array[&@backend.Backend],
  planner~ : &@plan.Planner,
) -> Sched raise @tensor.Refused {
  if backends.is_empty() {
    raise @tensor.Refused("a schedule needs at least one backend")
  }
  { backends, planner, plan: None, placements: [], }
}

///|
/// A schedule over these backends, with one buffer per value.
pub fn Sched::fresh(
  backends~ : Array[&@backend.Backend],
) -> Sched raise @tensor.Refused {
  let planner : &@plan.Planner = @plan.fresh
  Sched::new(backends~, planner~)
}

///|
/// The backends, in the order they were given.
pub fn Sched::backends(self : Sched) -> Array[&@backend.Backend] {
  self.backends.copy()
}

///|
/// The plan in force, or `None` before anything was reserved.
pub fn Sched::plan(self : Sched) -> @plan.Plan? {
  self.plan
}

///|
/// Pins a value to a backend.
///
/// Without a placement a value goes to the first backend that takes the step
/// writing it, which with one backend is the only answer.
pub fn Sched::set_tensor_backend(
  self : Sched,
  tensor~ : @tensor.Tensor,
  backend~ : &@backend.Backend,
) -> Unit raise @tensor.Refused {
  let index = self.index_of(backend)
  for placement in self.placements {
    if physical_equal(placement.tensor, tensor) {
      placement.backend = index
      return
    }
  }
  self.placements.push({ tensor, backend: index, })
}

///|
/// Plans the graph and gives every value its memory.
///
/// Reserving twice is harmless: a value that already has a place keeps it.
pub fn Sched::reserve(
  self : Sched,
  graph~ : @graph.Graph,
) -> @plan.Plan raise @tensor.Refused {
  let plan = self.planner.plan(graph~)
  self.plan = Some(plan)
  for slot in plan.slots() {
    let tensor = slot.tensor
    if tensor.storage() is None {
      let backend = self.backend_of(tensor)
      backend.alloc(tensor)
    }
  }
  plan
}

///|
/// Cuts the graph into runs of steps that one backend takes.
///
/// The steps keep their order; a boundary appears where the backend changes.
pub fn Sched::split(
  self : Sched,
  graph~ : @graph.Graph,
) -> Array[@backend.Slice] raise @tensor.Refused {
  let nodes = graph.nodes()
  let slices = []
  if nodes.is_empty() {
    return slices
  }
  let mut current = self.backend_for(nodes[0])
  let mut first = 0
  for i in 1..<nodes.length() {
    let backend = self.backend_for(nodes[i])
    if !physical_equal(backend, current) {
      slices.push(@backend.Slice::new(backend=current, first~, last=i))
      current = backend
      first = i
    }
  }
  slices.push(@backend.Slice::new(backend=current, first~, last=nodes.length()))
  slices
}

///|
/// Runs the graph: reserves what the plan asks for, then hands each slice to its
/// backend.
pub fn Sched::compute(
  self : Sched,
  graph~ : @graph.Graph,
) -> Unit raise @tensor.Refused {
  let _ = self.reserve(graph~)
  for slice in self.split(graph~) {
    slice.backend().compute(graph, slice)
  }
}

///|
fn Sched::index_of(
  self : Sched,
  backend : &@backend.Backend,
) -> Int32 raise @tensor.Refused {
  for i, known in self.backends {
    if physical_equal(known, backend) {
      return i
    }
  }
  raise @tensor.Refused(
    "backend \{backend.name()} is not one this schedule knows",
  )
}

///|
/// The backend a step runs on: the one its value was pinned to, or the first one
/// that takes the operation.
fn Sched::backend_for(
  self : Sched,
  node : @graph.Node,
) -> &@backend.Backend raise @tensor.Refused {
  match self.pinned(node.dst()) {
    Some(index) => self.backends[index]
    None => {
      for backend in self.backends {
        if backend.supports_op(node.op()) {
          return backend
        }
      }
      raise @tensor.Refused("no backend takes \{node.op().name()}")
    }
  }
}

///|
fn Sched::backend_of(
  self : Sched,
  tensor : @tensor.Tensor,
) -> &@backend.Backend {
  match self.pinned(tensor) {
    Some(index) => self.backends[index]
    None => self.backends[0]
  }
}

///|
fn Sched::pinned(self : Sched, tensor : @tensor.Tensor) -> Int32? {
  for placement in self.placements {
    if physical_equal(placement.tensor, tensor) {
      return Some(placement.backend)
    }
  }
  None
}
