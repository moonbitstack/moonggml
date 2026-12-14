// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Logical N-dimensional grid of device ranks (e.g. `[2, 4]` with axes
/// `["dp", "tp"]`).
#derive(Eq, @debug.Debug)
pub struct DeviceMesh {
  axes : Array[String]
  shape : Array[Int32]
  devices : Array[Int32]
}

///|
pub fn DeviceMesh::new(
  axes~ : Array[String],
  shape~ : Array[Int32],
  devices? : Array[Int32],
) -> DeviceMesh raise @tensor.Refused {
  if axes.is_empty() || axes.length() != shape.length() {
    raise @tensor.Refused(
      "DeviceMesh axes (\{axes.length()}) and shape (\{shape.length()}) must be non-empty and match",
    )
  }
  let mut total = 1
  for i, s in shape {
    if s < 1 {
      raise @tensor.Refused("DeviceMesh axis \{i} size must be >= 1, got \{s}")
    }
    total = total * s
  }
  let devs = match devices {
    Some(d) => {
      if d.length() != total {
        raise @tensor.Refused(
          "DeviceMesh expected \{total} devices, got \{d.length()}",
        )
      }
      d.copy()
    }
    None => Array::makei(total, fn(i) { i })
  }
  { axes: axes.copy(), shape: shape.copy(), devices: devs, }
}

///|
pub fn DeviceMesh::axes(self : DeviceMesh) -> Array[String] {
  self.axes.copy()
}

///|
pub fn DeviceMesh::shape(self : DeviceMesh) -> Array[Int32] {
  self.shape.copy()
}

///|
pub fn DeviceMesh::devices(self : DeviceMesh) -> Array[Int32] {
  self.devices.copy()
}

///|
pub fn DeviceMesh::world_size(self : DeviceMesh) -> Int32 {
  self.devices.length()
}

///|
pub fn DeviceMesh::ndim(self : DeviceMesh) -> Int32 {
  self.shape.length()
}

///|
pub fn DeviceMesh::axis_index(
  self : DeviceMesh,
  name : String,
) -> Int32 raise @tensor.Refused {
  for i, ax in self.axes {
    if ax == name {
      return i
    }
  }
  raise @tensor.Refused("DeviceMesh has no axis \"\{name}\"")
}

///|
pub fn DeviceMesh::axis_size(
  self : DeviceMesh,
  axis : Int32,
) -> Int32 raise @tensor.Refused {
  if axis < 0 || axis >= self.shape.length() {
    raise @tensor.Refused("DeviceMesh axis \{axis} out of range")
  }
  self.shape[axis]
}

///|
/// Converts a flat rank `0..<world_size` into N-D mesh coordinates.
pub fn DeviceMesh::coords_of(
  self : DeviceMesh,
  rank : Int32,
) -> Array[Int32] raise @tensor.Refused {
  if rank < 0 || rank >= self.world_size() {
    raise @tensor.Refused("rank \{rank} out of mesh bounds")
  }
  let n = self.shape.length()
  let coords = Array::make(n, 0)
  let mut rem = rank
  let mut i = n - 1
  while i >= 0 {
    coords[i] = rem % self.shape[i]
    rem = rem / self.shape[i]
    i = i - 1
  }
  coords
}

///|
/// Converts N-D mesh coordinates back into a flat rank.
pub fn DeviceMesh::rank_of(
  self : DeviceMesh,
  coords : Array[Int32],
) -> Int32 raise @tensor.Refused {
  if coords.length() != self.shape.length() {
    raise @tensor.Refused("coords length \{coords.length()} != mesh ndim")
  }
  let mut rank = 0
  for i, c in coords {
    if c < 0 || c >= self.shape[i] {
      raise @tensor.Refused("coord \{c} out of range for axis \{i}")
    }
    rank = rank * self.shape[i] + c
  }
  rank
}

///|
/// Returns all ranks in the collective subgroup along `mesh_axis` containing `rank`.
pub fn DeviceMesh::axis_group(
  self : DeviceMesh,
  rank : Int32,
  mesh_axis : Int32,
) -> Array[Int32] raise @tensor.Refused {
  if mesh_axis < 0 || mesh_axis >= self.shape.length() {
    raise @tensor.Refused("mesh_axis \{mesh_axis} out of range")
  }
  let coords = self.coords_of(rank)
  let group : Array[Int32] = []
  for k in 0..<self.shape[mesh_axis] {
    let c = coords.copy()
    c[mesh_axis] = k
    group.push(self.rank_of(c))
  }
  group
}

///|
/// How a tensor is partitioned across a `DeviceMesh`.
#derive(Eq, @debug.Debug)
pub(all) enum Sharding {
  Replicated
  Shard(axis~ : Int32, mesh_axis~ : Int32)
  Partial(op~ : @mpi.ReduceOp, mesh_axis~ : Int32)
  Spec(dims~ : Array[Int32?])
}

///|
pub impl Show for Sharding with fn output(self, logger) {
  match self {
    Replicated => logger.write_string("Replicated")
    Shard(axis~, mesh_axis~) =>
      logger.write_string("Shard(axis=\{axis}, mesh_axis=\{mesh_axis})")
    Partial(op=_, mesh_axis~) =>
      logger.write_string("Partial(mesh_axis=\{mesh_axis})")
    Spec(dims~) => logger.write_string("Spec(rank=\{dims.length()})")
  }
}

///|
/// Computes the local per-rank shape for a global tensor shape under `sharding`.
pub fn local_shape(
  mesh~ : DeviceMesh,
  global_ne~ : Array[Int32],
  sharding~ : Sharding,
) -> Array[Int32] raise @tensor.Refused {
  let out = global_ne.copy()
  match sharding {
    Replicated | Partial(_) => out
    Shard(axis~, mesh_axis~) => {
      if axis < 0 || axis >= out.length() {
        raise @tensor.Refused("Shard axis \{axis} out of range")
      }
      let parts = mesh.axis_size(mesh_axis)
      if out[axis] % parts != 0 {
        raise @tensor.Refused(
          "axis \{axis} length \{out[axis]} not divisible by mesh axis size \{parts}",
        )
      }
      out[axis] = out[axis] / parts
      out
    }
    Spec(dims~) => {
      for t_axis, m_opt in dims {
        match m_opt {
          Some(m_axis) => {
            if t_axis >= out.length() {
              raise @tensor.Refused("Spec axis \{t_axis} out of range")
            }
            let parts = mesh.axis_size(m_axis)
            if out[t_axis] % parts != 0 {
              raise @tensor.Refused(
                "axis \{t_axis} length \{out[t_axis]} not divisible by mesh axis size \{parts}",
              )
            }
            out[t_axis] = out[t_axis] / parts
          }
          None => ()
        }
      }
      out
    }
  }
}
