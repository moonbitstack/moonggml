// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Wgpu executes elementwise, MulMat, RmsNorm, fused and heterogeneous graphs on live Vulkan lavapipe matching CPU" {
  let live = @env.get_env_var("MOONGGML_VULKAN_LIVE") is Some(_)
  let vk = @vulkan.open()
  if !vk.available() {
    if live {
      abort(
        "MOONGGML_VULKAN_LIVE is set but Vulkan is unavailable: " + vk.reason(),
      )
    }
    return
  }
  let adapter = @moonwgpu.Instance::new(backend=vk).request_adapter()
  println("Vulkan adapter: \{adapter.info().device}")
  let device = adapter.request_device()
  let gpu : &@backend.Backend = @wgpu.Wgpu::new(
    device,
    adapter_name=adapter.info().device,
  )
  let cpu : &@backend.Backend = @cpu.cpu

  try {
    // 1. Elementwise Add, Sub, Mul, Scale, Relu
    let build_g1 = fn() -> (@graph.Graph, @tensor.Tensor) raise @tensor.Refused {
      let ctx1 = @graph.Ctx::new()
      let a1 = ctx1.input(
        @tensor.Tensor::from_f32(ne=[6], data=[
          1.0F,
          -2.0F,
          3.0F,
          -4.0F,
          5.0F,
          0.5F,
        ]),
      )
      let b1 = ctx1.input(
        @tensor.Tensor::from_f32(ne=[6], data=[
          2.0F,
          1.0F,
          -1.0F,
          2.0F,
          3.0F,
          0.5F,
        ]),
      )
      let out1 = ctx1.output(
        ctx1.relu(
          ctx1.scale(ctx1.mul(ctx1.sub(ctx1.add(a1, b1), b1), b1), scale=0.5F),
        ),
      )
      (ctx1.graph(), out1)
    }

    let (g1_gpu, out1_gpu) = build_g1()
    let s_gpu = @sched.Sched::fresh(backends=[gpu])
    s_gpu.compute(graph=g1_gpu)
    let got1 = @tensor.Tensor::of_bytes(
      dtype=@tensor.F32,
      ne=out1_gpu.ne(),
      bytes=s_gpu.read_back(out1_gpu),
    ).to_f32()

    let (g1_cpu, out1_cpu) = build_g1()
    let s_cpu = @sched.Sched::fresh(backends=[cpu])
    s_cpu.compute(graph=g1_cpu)
    let want1 = out1_cpu.to_f32()
    for i in 0..<want1.length() {
      assert_true((got1[i] - want1[i]).abs() < 1.0e-4F)
    }

    // 2. Heterogeneous [wgpu, cpu] with MulMat + RmsNorm on GPU -> Silu + ArgMax on CPU
    let build_g2 = fn() -> (@graph.Graph, @tensor.Tensor, @tensor.Tensor) raise @tensor.Refused {
      let ctx2 = @graph.Ctx::new()
      let w = ctx2.input(
        @tensor.Tensor::from_f32(ne=[4, 3], data=[
          0.5F,
          -0.2F,
          0.3F,
          0.1F,
          0.1F,
          0.6F,
          -0.4F,
          0.2F,
          -0.3F,
          0.4F,
          0.7F,
          0.5F,
        ]),
      )
      let x = ctx2.input(
        @tensor.Tensor::from_f32(ne=[4, 2], data=[
          1.0F,
          0.5F,
          -0.5F,
          1.0F,
          0.2F,
          0.8F,
          0.4F,
          -0.6F,
        ]),
      )
      let proj = ctx2.mul_mat(w, x)
      let norm = ctx2.rms_norm(proj, eps=1.0e-5F)
      let act = ctx2.silu(norm)
      let arg = ctx2.argmax(act)
      let _ = ctx2.output(act)
      let _ = ctx2.output(arg)
      (ctx2.graph(), act, arg)
    }

    let (g2_het, het_act_t, het_arg_t) = build_g2()
    let s_het = @sched.Sched::fresh(backends=[gpu, cpu])
    let slices = s_het.split(graph=g2_het)
    assert_eq(slices.length(), 2)
    assert_eq(slices[0].backend().name(), "wgpu")
    assert_eq(slices[1].backend().name(), "cpu")
    s_het.compute(graph=g2_het)
    let het_act = het_act_t.to_f32()
    let het_arg = het_arg_t.to_i32()

    let (g2_ref, ref_act_t, ref_arg_t) = build_g2()
    let s_ref = @sched.Sched::fresh(backends=[cpu])
    s_ref.compute(graph=g2_ref)
    let ref_act = ref_act_t.to_f32()
    let ref_arg = ref_arg_t.to_i32()
    assert_eq(het_arg, ref_arg)
    for i in 0..<ref_act.length() {
      assert_true((het_act[i] - ref_act[i]).abs() < 1.0e-4F)
    }

    // 3. Fused RewritePass + FusePass graph on live Vulkan GPU
    let build_g3 = fn() -> (@graph.Graph, @tensor.Tensor) raise @tensor.Refused {
      let ctx3 = @graph.Ctx::new()
      let wf = ctx3.input(
        @tensor.Tensor::from_f32(ne=[4, 4], data=Array::make(16, 0.25F)),
      )
      let xf = ctx3.input(
        @tensor.Tensor::from_f32(ne=[4, 4], data=Array::make(16, 1.0F)),
      )
      let fused_out = ctx3.output(
        ctx3.mul_mat(ctx3.transpose(ctx3.transpose(ctx3.transpose(wf))), xf),
      )
      let passes = @plan.Passes::of(list=[@plan.rewrite, @plan.fuse])
      (passes.run(graph=ctx3.graph()), fused_out)
    }

    let (g3_gpu, out3_gpu) = build_g3()
    let s3_gpu = @sched.Sched::fresh(backends=[gpu])
    s3_gpu.compute(graph=g3_gpu)
    let got3 = @tensor.Tensor::of_bytes(
      dtype=@tensor.F32,
      ne=out3_gpu.ne(),
      bytes=s3_gpu.read_back(out3_gpu),
    ).to_f32()

    let (g3_cpu, out3_cpu) = build_g3()
    let s3_cpu = @sched.Sched::fresh(backends=[cpu])
    s3_cpu.compute(graph=g3_cpu)
    let want3 = out3_cpu.to_f32()
    for i in 0..<want3.length() {
      assert_true((got3[i] - want3[i]).abs() < 1.0e-4F)
    }
  } catch {
    @kernel.Refused::BackendFailure(msg) =>
      fail("vulkan BackendFailure: " + msg)
    err => fail("vulkan error: " + Show::to_string(err))
  }
  vk.close()
}
