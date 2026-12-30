// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The vocabulary: N-D tensors, shapes, device domain, errors, and storage.
pub using @tensor {
  type Dims,
  type Dtype,
  type Tensor,
  type DeviceKind,
  trait Storage,
  type HostStorage,
  type Refused,
  type Exceeded,
  type Broken,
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
  type Captured,
}

///|
/// The plan and passes: `Arena` static reuse, `RewritePass` e-graph
/// simplification, `FusePass` tiled kernel fusion, and `Planner`/`Pass` seams.
pub using @plan {
  type Plan,
  type Slot,
  trait Planner,
  type Fresh,
  type Arena,
  trait Pass,
  type Passes,
  type RewritePass,
  type FusePass,
  type PlanConfig,
}

///|
/// Multi-device logical mesh, sharding specs, and collective lowering.
pub using @mesh {
  type DeviceMesh,
  type Sharding,
  type CollectiveKind,
  type CollectiveStep,
}

///|
/// A backend, and the range of steps it is handed.
pub using @backend {trait Backend, type Slice}

///|
/// The schedule and pre-compiled replay handle that tie them together.
pub using @sched {type Sched, type ExecutableGraph}

///|
/// Built-in CPU and WebGPU/Vulkan backends.
pub using @cpu {type Cpu, type CpuConfig}

///|
pub using @wgpu {type Wgpu, type WgpuStorage, type WgpuConfig, type SlabPool}
