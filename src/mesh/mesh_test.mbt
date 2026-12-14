// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "DeviceMesh coordinates, axis groups and local_shape" {
  let mesh = @mesh.DeviceMesh::new(axes=["dp", "tp"], shape=[2, 4])
  assert_eq(mesh.world_size(), 8)
  assert_eq(mesh.ndim(), 2)
  assert_eq(mesh.axis_index("tp"), 1)
  assert_eq(mesh.coords_of(5), [1, 1])
  assert_eq(mesh.rank_of([1, 1]), 5)
  assert_eq(mesh.axis_group(5, 1), [4, 5, 6, 7])
  assert_eq(mesh.axis_group(5, 0), [1, 5])

  let sharded = @mesh.local_shape(
    mesh~,
    global_ne=[16, 8],
    sharding=@mesh.Shard(axis=0, mesh_axis=1),
  )
  assert_eq(sharded, [4, 8])

  let steps = @mesh.plan_reshard(
    mesh~,
    src=@mesh.Partial(op=@mpi.Sum, mesh_axis=1),
    dst=@mesh.Replicated,
    rank=5,
  )
  assert_eq(steps.length(), 1)
  assert_eq(steps[0].kind, @mesh.AllReduce(@mpi.Sum))
  assert_eq(steps[0].group_ranks, [4, 5, 6, 7])
}
