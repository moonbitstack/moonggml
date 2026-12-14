// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn run_add(node : @graph.Node, vector : Bool) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  add_f32(
    dst.image(),
    dst.byte_offset(),
    src[0].image(),
    src[0].byte_offset(),
    src[1].image(),
    src[1].byte_offset(),
    dst.n_elements(),
    vector,
  )
}

///|
fn run_sub(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let b = src[1].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let b_off = src[1].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(
      d,
      d_off + i,
      @tensor.read_f32_at(a, a_off + i) - @tensor.read_f32_at(b, b_off + i),
    )
  }
}

///|
fn run_mul(node : @graph.Node, vector : Bool) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  mul_f32(
    dst.image(),
    dst.byte_offset(),
    src[0].image(),
    src[0].byte_offset(),
    src[1].image(),
    src[1].byte_offset(),
    dst.n_elements(),
    vector,
  )
}

///|
fn run_div(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let b = src[1].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let b_off = src[1].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    let bv = @tensor.read_f32_at(b, b_off + i)
    let q = if bv == 0.0F {
      0.0F
    } else {
      @tensor.read_f32_at(a, a_off + i) / bv
    }
    @tensor.write_f32_at(d, d_off + i, q)
  }
}

///|
fn run_scale(
  node : @graph.Node,
  factor : Float,
  vector : Bool,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  scale_f32(
    dst.image(),
    dst.byte_offset(),
    src[0].image(),
    src[0].byte_offset(),
    dst.n_elements(),
    factor,
    vector,
  )
}

///|
fn run_relu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    let v = @tensor.read_f32_at(a, a_off + i)
    @tensor.write_f32_at(d, d_off + i, if v > 0.0F { v } else { 0.0F })
  }
}

///|
fn run_exp(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(
      d,
      d_off + i,
      @math.expf(@tensor.read_f32_at(a, a_off + i)),
    )
  }
}

///|
fn run_log(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(
      d,
      d_off + i,
      @math.lnf(@tensor.read_f32_at(a, a_off + i)),
    )
  }
}

///|
fn run_tanh(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(
      d,
      d_off + i,
      @math.tanhf(@tensor.read_f32_at(a, a_off + i)),
    )
  }
}

///|
fn run_neg(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, d_off + i, -@tensor.read_f32_at(a, a_off + i))
  }
}

///|
fn run_sqrt(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, d_off + i, @tensor.read_f32_at(a, a_off + i).sqrt())
  }
}

///|
fn run_sum(node : @graph.Node, axis : Int32) -> Unit raise @tensor.Refused {
  let src = node.src()[0]
  let dst = node.dst()
  let a = src.image()
  let d = dst.image()
  let a_off = src.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let d_ne = dst.ne()
  let rank = dst.ndim()
  let axis_len = src.dim(axis)
  let s_strides = Array::make(rank, 1)
  for k in 1..<rank {
    s_strides[k] = s_strides[k - 1] * src.dim(k - 1)
  }
  let out_total = dst.n_elements()
  for flat in 0..<out_total {
    let mut rem = flat
    let mut base_idx = 0
    for k in 0..<rank {
      let coord = rem % d_ne[k]
      rem = rem / d_ne[k]
      base_idx = base_idx + coord * s_strides[k]
    }
    let mut acc = 0.0
    for j in 0..<axis_len {
      let idx = base_idx + j * s_strides[axis]
      acc = acc + @tensor.read_f32_at(a, a_off + idx).to_double()
    }
    @tensor.write_f32_at(d, d_off + flat, Float::from_double(acc))
  }
}

///|
fn run_fused_tile(
  node : @graph.Node,
  spec : @kernel.KernelSpec,
) -> Unit raise @tensor.Refused {
  let inputs : Array[Array[Double]] = []
  for s in node.src() {
    let vals = s.to_f32()
    let dvals = Array::makei(vals.length(), fn(i) { vals[i].to_double() })
    inputs.push(dvals)
  }
  let tile_cpu = @tile_cpu.CpuBackend::new()
  let outs = tile_cpu.execute(spec, inputs) catch {
    err => raise @tensor.Refused(Show::to_string(err))
  }
  let dst = node.dst()
  let d = dst.image()
  let d_off = dst.byte_offset() / 4
  let out0 = outs[0]
  for i in 0..<dst.n_elements() {
    @tensor.write_f32_at(d, d_off + i, Float::from_double(out0[i]))
  }
}

///|
/// `x / (1 + exp(-x))`.
fn silu(x : Float) -> Float {
  x / (1.0F + @math.expf(-x))
}

///|
/// The tanh form of the Gaussian error linear unit, which is the one models are
/// trained with: `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
fn gelu(x : Float) -> Float {
  let inner = 0.7978845608028654F * x * (1.0F + 0.044715F * x * x)
  0.5F * x * (1.0F + @math.tanhf(inner))
}

///|
fn run_silu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, d_off + i, silu(@tensor.read_f32_at(a, a_off + i)))
  }
}

///|
fn run_gelu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    @tensor.write_f32_at(d, d_off + i, gelu(@tensor.read_f32_at(a, a_off + i)))
  }
}

///|
fn run_swiglu(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let a = src[0].image()
  let gate = src[1].image()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let g_off = src[1].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n = dst.n_elements()
  for i in 0..<n {
    let x = @tensor.read_f32_at(a, a_off + i)
    @tensor.write_f32_at(
      d,
      d_off + i,
      silu(x) * @tensor.read_f32_at(gate, g_off + i),
    )
  }
}

///|
/// A copy of the bytes, honouring `byte_offset` on source and destination.
fn run_copy(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let dst = node.dst()
  let from = src[0].bytes()
  let image = dst.image()
  let d_off = dst.byte_offset()
  for i in 0..<from.length() {
    image[d_off + i] = from[i]
  }
}
