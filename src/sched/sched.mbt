// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Which backend a value was asked to live on.
struct Placement {
  tensor : @tensor.Tensor
  mut backend : Int32
}

///|
/// Runs a graph across one or more backends (`cpu`, `wgpu`, `moonwnpu`, custom),
/// using either `Fresh` or `Arena` memory planning and bridging cross-device
/// slice boundaries automatically.
pub struct Sched {
  backends : Array[&@backend.Backend]
  planner : &@plan.Planner
  mut plan : @plan.Plan?
  placements : Array[Placement]
  owners : Array[Placement]
  mut copy_count : Int32
  mut copy_bytes : Int64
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
  {
    backends,
    planner,
    plan: None,
    placements: [],
    owners: [],
    copy_count: 0,
    copy_bytes: 0L,
  }
}

///|
/// Number of cross-device tensor copies executed so far.
pub fn Sched::copy_count(self : Sched) -> Int32 {
  self.copy_count
}

///|
/// Total bytes copied across devices so far.
pub fn Sched::copy_bytes(self : Sched) -> Int64 {
  self.copy_bytes
}

///|
/// Resets cross-device copy counters to zero.
pub fn Sched::reset_stats(self : Sched) -> Unit {
  self.copy_count = 0
  self.copy_bytes = 0L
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
/// A schedule over these backends, packing intermediate lifetimes into a
/// single reusable `Arena` slab with `Donate` aliasing.
pub fn Sched::arena(
  backends~ : Array[&@backend.Backend],
) -> Sched raise @tensor.Refused {
  let planner : &@plan.Planner = @plan.arena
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
fn Sched::set_owner(
  self : Sched,
  tensor : @tensor.Tensor,
  backend : &@backend.Backend,
) -> Unit raise @tensor.Refused {
  let index = self.index_of(backend)
  for owner in self.owners {
    if physical_equal(owner.tensor, tensor) {
      owner.backend = index
      return
    }
  }
  self.owners.push({ tensor, backend: index, })
}

///|
fn Sched::owner_of(self : Sched, tensor : @tensor.Tensor) -> &@backend.Backend {
  for owner in self.owners {
    if physical_equal(owner.tensor, tensor) {
      return self.backends[owner.backend]
    }
  }
  self.backend_of(tensor)
}

///|
/// Plans the graph and gives every value its memory, honouring `Arena` slabs
/// and `Donate` in-place buffer aliasing.
pub fn Sched::reserve(
  self : Sched,
  graph~ : @graph.Graph,
) -> @plan.Plan raise @tensor.Refused {
  let plan = self.planner.plan(graph~)
  self.plan = Some(plan)
  let nodes = graph.nodes()
  let slots = plan.slots()
  let mut host_arena : @tensor.HostStorage? = None

  for i, slot in slots {
    let tensor = slot.tensor
    let target_backend = if i < nodes.length() {
      self.backend_for(nodes[i])
    } else {
      self.backend_of(tensor)
    }
    self.set_owner(tensor, target_backend)

    match slot.aliased_from {
      Some(src_tensor) =>
        match src_tensor.storage() {
          Some(st) => {
            tensor.set_storage(st)
            tensor.set_byte_offset(src_tensor.byte_offset())
            continue
          }
          None => ()
        }
      None => ()
    }

    if plan.has_arena() && target_backend.name() == "cpu" {
      let slab = match host_arena {
        Some(s) => s
        None => {
          let total = if plan.arena_bytes() < 1 {
            1
          } else {
            plan.arena_bytes()
          }
          let s = @tensor.HostStorage::new(byte_len=total)
          host_arena = Some(s)
          s
        }
      }
      tensor.set_storage(slab)
      tensor.set_byte_offset(slot.offset)
    } else {
      match tensor.storage() {
        None => target_backend.alloc(tensor)
        Some(st) => {
          let is_host = st.host_image() is Some(_)
          let want_host = target_backend.name() == "cpu"
          if is_host != want_host {
            target_backend.alloc(tensor)
          }
        }
      }
    }
  }
  plan
}

///|
/// Cuts the graph into runs of steps that one backend takes.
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
fn Sched::bridge_slice_inputs(
  self : Sched,
  graph : @graph.Graph,
  slice : @backend.Slice,
) -> Unit raise @tensor.Refused {
  let nodes = graph.nodes()
  let target = slice.backend()
  for i in slice.first()..<slice.last() {
    for src in nodes[i].src() {
      let owner = self.owner_of(src)
      let needs_host_bridge = match src.storage() {
        Some(st) =>
          match st.device_kind() {
            @tensor.Host => target.name() != "cpu"
            _ => !physical_equal(owner, target)
          }
        None => false
      }
      if needs_host_bridge {
        let bytes = if src.storage() is Some(st) &&
          st.device_kind() == @tensor.Host {
          src.bytes()
        } else {
          owner.read_back(src)
        }
        target.alloc(src)
        target.upload(src, bytes)
        self.copy_count = self.copy_count + 1
        self.copy_bytes = self.copy_bytes + bytes.length().to_int64()
        self.set_owner(src, target)
      }
    }
  }
}

///|
/// Runs the graph: reserves what the plan asks for, bridges cross-device
/// inputs when slices span multiple backends, and executes each slice.
pub fn Sched::compute(
  self : Sched,
  graph~ : @graph.Graph,
) -> Unit raise @tensor.Refused {
  let _ = self.reserve(graph~)
  for slice in self.split(graph~) {
    if self.backends.length() > 1 {
      self.bridge_slice_inputs(graph, slice)
    }
    slice.backend().compute(graph, slice)
  }
}

///|
/// Reads a tensor's bytes back from whichever backend currently owns it.
pub fn Sched::read_back(
  self : Sched,
  tensor : @tensor.Tensor,
) -> Bytes raise @tensor.Refused {
  match tensor.storage() {
    Some(st) =>
      match st.device_kind() {
        @tensor.Host => tensor.bytes()
        _ => self.owner_of(tensor).read_back(tensor)
      }
    None =>
      raise @tensor.Refused(
        "tensor \"\{tensor.name()}\" has no storage; it has not run yet",
      )
  }
}

///|
/// Applies `passes` to `graph`, then executes the rewritten graph.
pub fn Sched::run_with_passes(
  self : Sched,
  graph~ : @graph.Graph,
  passes~ : @plan.Passes,
) -> @graph.Graph raise @tensor.Refused {
  let rewritten = passes.run(graph~)
  self.compute(graph=rewritten)
  rewritten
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
