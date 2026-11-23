// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The vocabulary: a tensor, its type, the error everything raises, and the
/// storage a value names.
pub using @tensor {
  type Dtype,
  type Tensor,
  trait Storage,
  type HostStorage,
  type Refused,
}

///|
/// The graph: a context that builds it, the steps it holds, and the rotation
/// configuration a transformer attention passes in.
pub using @graph {
  type Ctx,
  type Graph,
  type Node,
  type Op,
  type Rope,
  type RopeMode,
}

///|
/// The plan and the two seams around it: a pass rewrites a graph, a planner
/// decides where each value lives.
pub using @plan {
  type Plan,
  type Slot,
  trait Planner,
  type Fresh,
  trait Pass,
  type Passes,
}

///|
/// A backend, and the range of steps it is handed.
pub using @backend {trait Backend, type Slice}

///|
/// The schedule that ties them together.
pub using @sched {type Sched}

///|
/// The backend that needs nothing.
pub using @cpu {type Cpu}
