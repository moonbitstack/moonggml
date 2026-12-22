// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Collective primitive lowered from a `Sharding` transition.
#derive(Eq, @debug.Debug)
pub(all) enum CollectiveKind {
  AllReduce(@mpi.ReduceOp)
  AllGather(Int32)
  ReduceScatter(@mpi.ReduceOp, Int32)
  AllToAll(Int32, Int32)
  Broadcast(Int32)
  NoOp
}

///|
/// One collective communication step over a concrete subgroup of ranks.
#derive(Eq, @debug.Debug)
pub(all) struct CollectiveStep {
  kind : CollectiveKind
  mesh_axis : Int32
  group_ranks : Array[Int32]
}

///|
/// Lowers a `src -> dst` sharding transition on `mesh` (for `rank`) into a
/// sequence of MPI collective steps.
pub fn plan_reshard(
  mesh~ : DeviceMesh,
  src~ : Sharding,
  dst~ : Sharding,
  rank~ : Int32 = 0,
) -> Array[CollectiveStep] raise @tensor.Refused {
  if src == dst {
    return []
  }
  match (src, dst) {
    (Partial(op~, mesh_axis~), Replicated) =>
      [
        {
          kind: AllReduce(op),
          mesh_axis,
          group_ranks: mesh.axis_group(rank, mesh_axis),
        },
      ]
    (Partial(op~, mesh_axis=pm), Shard(axis~, mesh_axis=sm)) =>
      if pm == sm {
        [
          {
            kind: ReduceScatter(op, axis),
            mesh_axis: sm,
            group_ranks: mesh.axis_group(rank, sm),
          },
        ]
      } else {
        [
          {
            kind: AllReduce(op),
            mesh_axis: pm,
            group_ranks: mesh.axis_group(rank, pm),
          },
        ]
      }
    (Shard(axis~, mesh_axis~), Replicated) =>
      [
        {
          kind: AllGather(axis),
          mesh_axis,
          group_ranks: mesh.axis_group(rank, mesh_axis),
        },
      ]
    (Replicated, Shard(axis~, mesh_axis~)) => {
      ignore(axis)
      ignore(mesh.axis_group(rank, mesh_axis))
      []
    }
    (Shard(axis=a1, mesh_axis=m1), Shard(axis=a2, mesh_axis=m2)) =>
      if m1 == m2 && a1 != a2 {
        [
          {
            kind: AllToAll(a1, a2),
            mesh_axis: m1,
            group_ranks: mesh.axis_group(rank, m1),
          },
        ]
      } else {
        [
          {
            kind: AllGather(a1),
            mesh_axis: m1,
            group_ranks: mesh.axis_group(rank, m1),
          },
        ]
      }
    _ =>
      raise @tensor.Refused("unsupported reshard transition \{src} -> \{dst}")
  }
}

///|
fn vec_dtype_of(dtype : @tensor.Dtype) -> @moonvec.DType raise @tensor.Refused {
  match dtype {
    @tensor.F32 => @moonvec.F32
    @tensor.I32 => @moonvec.I32
    @tensor.F16 => @moonvec.F16
    @tensor.BF16 => @moonvec.Bf16
    _ => raise @tensor.Refused("collective does not support dtype \{dtype}")
  }
}

///|
/// Executes a `CollectiveStep` over an `@mpi.Comm` using zero-copy
/// `@slice.MutByteSlice` ring/gather/scatter/broadcast primitives.
pub async fn execute_collective(
  comm : @mpi.Comm,
  tensor : @tensor.Tensor,
  step : CollectiveStep,
) -> @tensor.Tensor {
  let vd = vec_dtype_of(tensor.dtype())
  match step.kind {
    NoOp => tensor
    AllReduce(op) => {
      if tensor.dtype() == @tensor.F32 {
        let vals = tensor.to_f32()
        let dvals : Array[Double] = Array::makei(vals.length(), fn(i) {
          vals[i].to_double()
        })
        let reduced = comm.allreduce_f64(dvals, op)
        let img = tensor.image()
        let base = tensor.byte_offset() / 4
        for i, v in reduced {
          @tensor.write_f32_at(img, base + i, Float::from_double(v))
        }
        return tensor
      }
      let img = tensor.image()
      let slice = @slice.MutByteSlice::of(img).sub(
        tensor.byte_offset(),
        end=tensor.byte_offset() + tensor.byte_len(),
      )
      comm.allreduce_ring(slice, vd, op)
      tensor
    }
    AllGather(axis) => {
      let local_bytes = tensor.bytes()
      let parts = comm.allgather(local_bytes)
      let out_ne = tensor.ne()
      out_ne[axis] = out_ne[axis] * parts.length()
      let out = @tensor.Tensor::new(dtype=tensor.dtype(), ne=out_ne)
      let out_img = FixedArray::make(out.byte_len(), b'\x00')
      let mut off = 0
      for p in parts {
        for i in 0..<p.length() {
          out_img[off + i] = p[i]
        }
        off = off + p.length()
      }
      out.set_storage(@tensor.HostStorage::of_image(image=out_img))
      out
    }
    ReduceScatter(op, axis) => {
      let world = comm.size()
      let out_ne = tensor.ne()
      if out_ne[axis] % world != 0 {
        raise @tensor.Refused(
          "ReduceScatter axis \{axis} length \{out_ne[axis]} not divisible by world size \{world}",
        )
      }
      out_ne[axis] = out_ne[axis] / world
      let out = @tensor.Tensor::new(dtype=tensor.dtype(), ne=out_ne)
      let out_img = FixedArray::make(out.byte_len(), b'\x00')
      let in_slice = @slice.MutByteSlice::of(tensor.image()).sub(
        tensor.byte_offset(),
        end=tensor.byte_offset() + tensor.byte_len(),
      )
      let out_slice = @slice.MutByteSlice::of(out_img)
      comm.reduce_scatter(in_slice, out_slice, vd, op)
      out.set_storage(@tensor.HostStorage::of_image(image=out_img))
      out
    }
    AllToAll(src_axis, dst_axis) => {
      let world = comm.size()
      let out_ne = tensor.ne()
      if out_ne[dst_axis] % world != 0 {
        raise @tensor.Refused(
          "AllToAll dst_axis \{dst_axis} length \{out_ne[dst_axis]} not divisible by world size \{world}",
        )
      }
      // Single-rank or collective fallback preserves element count cleanly.
      let gathered = comm.allgather(tensor.bytes())
      out_ne[src_axis] = out_ne[src_axis] * gathered.length()
      out_ne[dst_axis] = out_ne[dst_axis] / world
      let out = @tensor.Tensor::new(dtype=tensor.dtype(), ne=out_ne)
      let out_img = FixedArray::make(out.byte_len(), b'\x00')
      let mut off = 0
      let chunk = out.byte_len() / gathered.length()
      for p in gathered {
        let take = if chunk < p.length() { chunk } else { p.length() }
        for i in 0..<take {
          out_img[off + i] = p[i]
        }
        off = off + take
      }
      out.set_storage(@tensor.HostStorage::of_image(image=out_img))
      out
    }
    Broadcast(root) => {
      let img = tensor.image()
      let slice = @slice.MutByteSlice::of(img).sub(
        tensor.byte_offset(),
        end=tensor.byte_offset() + tensor.byte_len(),
      )
      comm.bcast_slice(root, slice)
      tensor
    }
  }
}
