// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
async test "execute_collective runs AllReduce(Sum) and AllGather across 4 MPI ranks" {
  let fabric = @mpi.MemoryFabric::new(4)
  let comms = @mpi.Comm::world(fabric, 4)
  let mesh = @mesh.DeviceMesh::new(axes=["tp"], shape=[4])
  let ar_steps = @mesh.plan_reshard(
    mesh~,
    src=@mesh.Partial(op=@mpi.Sum, mesh_axis=0),
    dst=@mesh.Replicated,
    rank=0,
  )
  let gathered : Array[Array[Float]] = Array::make(4, [])
  @async.with_task_group(group => {
    for r in 0..<4 {
      group.spawn_bg(async fn() {
        let base = Float::from_int(r + 1)
        let t = @tensor.Tensor::from_f32(ne=[2], data=[base, base * 10.0F])
        let reduced = @mesh.execute_collective(comms[r], t, ar_steps[0])
        gathered[r] = reduced.to_f32()
      })
    }
  })
  // 1 + 2 + 3 + 4 = 10, 10 + 20 + 30 + 40 = 100
  for r in 0..<4 {
    assert_eq(gathered[r], [10.0F, 100.0F])
  }

  let ag_steps = @mesh.plan_reshard(
    mesh~,
    src=@mesh.Shard(axis=0, mesh_axis=0),
    dst=@mesh.Replicated,
    rank=0,
  )
  let ag_out : Array[Array[Float]] = Array::make(4, [])
  @async.with_task_group(group => {
    for r in 0..<4 {
      group.spawn_bg(async fn() {
        let t = @tensor.Tensor::from_f32(ne=[1], data=[Float::from_int(r + 1)])
        let full = @mesh.execute_collective(comms[r], t, ag_steps[0])
        ag_out[r] = full.to_f32()
      })
    }
  })
  for r in 0..<4 {
    assert_eq(ag_out[r], [1.0F, 2.0F, 3.0F, 4.0F])
  }
}
