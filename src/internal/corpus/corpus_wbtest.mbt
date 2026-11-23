// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Replays every case in the corpus and fails on the first value that differs.
///
/// Exact where the arithmetic is exact — a copy, a gather, a dequantisation, a
/// written block — and to a relative tolerance where a sum is taken in a
/// different order or through a different library's exponential. The tolerances
/// are the ones the README states.
test "the corpus, on the vector path" {
  replay_all(true)
}

///|
test "the corpus, on the scalar path" {
  replay_all(false)
}

///|
fn replay_all(vector : Bool) -> Unit raise @tensor.Refused {
  let all = cases()
  if all.length() < 60 {
    raise @tensor.Refused(
      "the corpus has \{all.length()} cases; it should carry every operation",
    )
  }
  for c in all {
    replay(c, vector)
  }
}

///|
fn replay(c : Case, vector : Bool) -> Unit raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  match c.kind {
    Dequantize => {
      let table = @tensor.Tensor::of_bytes(
        dtype=c.dtype,
        ne=c.ne,
        bytes=bytes_of(c.raw),
      )
      let got = @quant.dequantize_row(
        dtype=c.dtype,
        image=table.image(),
        n=c.ne[0],
      )
      check_exact(c, got, c.out)
    }
    Quantize => {
      let image = FixedArray::make(c.out_bytes.length(), b'\x00')
      @quant.quantize_into(dtype=c.dtype, values=floats_of(c.src)[:], image~)
      check_bytes(c, image, c.out_bytes)
    }
    MulMat => {
      let k = c.shape[0]
      let m = c.shape[1]
      let n = c.shape[2]
      let a = input_tensor(c, [k, m])
      let b = @tensor.Tensor::from_f32_bits(ne=[k, n], bits=c.src1)
      let out = ctx.mul_mat(a, b)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 1.0e-4, 1.0e-6)
    }
    GetRows => {
      let table = input_tensor(c, c.shape)
      let ids = @tensor.Tensor::from_i32(ne=[c.ids.length()], data=c.ids)
      let out = ctx.get_rows(table, ids)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    Add => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let b = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src1)
      let out = ctx.add(a, b)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    Mul => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let b = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src1)
      let out = ctx.mul(a, b)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    Scale => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = ctx.scale(a, scale=float_of(c.param[0]))
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    RmsNorm => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = ctx.rms_norm(a, eps=float_of(c.param[0]))
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 1.0e-5, 1.0e-6)
    }
    Norm => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = ctx.norm(a, eps=float_of(c.param[0]))
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 1.0e-5, 1.0e-6)
    }
    SoftMax => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = if c.mask.length() > 0 {
        let mask = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.mask)
        ctx.soft_max(a, mask~, scale=float_of(c.param[0]))
      } else {
        ctx.soft_max(a, scale=float_of(c.param[0]))
      }
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 1.0e-5, 1.0e-7)
    }
    Silu => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = ctx.silu(a)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 1.0e-5, 1.0e-7)
    }
    Gelu => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = ctx.gelu(a)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 5.0e-3, 1.0e-5)
    }
    SwiGlu => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let gate = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src1)
      let out = ctx.swiglu(a, gate)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 1.0e-5, 1.0e-7)
    }
    Cpy => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = ctx.cpy(a)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    Cont => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = ctx.cont(a)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    Permute => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.shape, bits=c.src)
      let out = ctx.permute(a, axes=c.aux)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    Transpose => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.shape, bits=c.src)
      let out = ctx.transpose(a)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    View => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.shape, bits=c.src)
      let out = ctx.view(a, ne=c.ne)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    Reshape => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.shape, bits=c.src)
      let out = ctx.reshape(a, ne=c.ne)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    ArgMax => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.shape, bits=c.src)
      let out = ctx.argmax(a)
      run_graph(ctx, out, vector)
      let got = out.to_i32()
      for i in 0..<c.ints.length() {
        if got[i] != c.ints[i] {
          raise @tensor.Refused(
            "\{c.name}: the argmax of row \{i} is \{got[i]}, the reference has \{c.ints[i]}",
          )
        }
      }
    }
    Rope => replay_rope(c, vector, @graph.Norm)
    RopeNeoX => {
      let cfg : @graph.Rope = {
        n_dims: c.aux[0],
        mode: @graph.NeoX,
        freq_base: float_of(c.param[0]),
        freq_scale: float_of(c.param[1]),
        ext_factor: float_of(c.param[2]),
        attn_factor: float_of(c.param[3]),
        beta_fast: float_of(c.param[4]),
        beta_slow: float_of(c.param[5]),
        n_ctx_orig: c.aux[1],
      }
      replay_rope_with(c, vector, cfg)
    }
  }
}

///|
fn replay_rope(
  c : Case,
  vector : Bool,
  mode : @graph.RopeMode,
) -> Unit raise @tensor.Refused {
  let cfg : @graph.Rope = {
    n_dims: c.aux[0],
    mode,
    freq_base: float_of(c.param[0]),
    freq_scale: float_of(c.param[1]),
    ext_factor: float_of(c.param[2]),
    attn_factor: float_of(c.param[3]),
    beta_fast: float_of(c.param[4]),
    beta_slow: float_of(c.param[5]),
    n_ctx_orig: c.aux[1],
  }
  replay_rope_with(c, vector, cfg)
}

///|
fn replay_rope_with(
  c : Case,
  vector : Bool,
  cfg : @graph.Rope,
) -> Unit raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
  let positions = @tensor.Tensor::from_i32(ne=[c.ids.length()], data=c.ids)
  let out = ctx.rope(a, positions, rope=cfg)
  run_graph(ctx, out, vector)
  check_close(c, bits_of(out), c.out, 1.0e-5, 1.0e-6)
}

///|
fn input_tensor(
  c : Case,
  ne : Array[Int32],
) -> @tensor.Tensor raise @tensor.Refused {
  if c.raw.length() > 0 {
    @tensor.Tensor::of_bytes(dtype=c.dtype, ne~, bytes=bytes_of(c.raw))
  } else {
    @tensor.Tensor::from_f32_bits(ne~, bits=c.src)
  }
}

///|
fn run_graph(
  ctx : @graph.Ctx,
  out : @tensor.Tensor,
  vector : Bool,
) -> Unit raise @tensor.Refused {
  let _ = ctx.output(out)
  let backend : &@backend.Backend = if vector {
    @cpu.cpu
  } else {
    @cpu.Cpu::new(vector=false)
  }
  let sched = @sched.Sched::fresh(backends=[backend])
  sched.compute(graph=ctx.graph())
}

///|
fn bits_of(tensor : @tensor.Tensor) -> Array[Int32] raise @tensor.Refused {
  let image = tensor.image()
  let n = tensor.n_elements()
  let out = Array::make(n, 0)
  for i in 0..<n {
    out[i] = @tensor.read_f32_at(image, i).reinterpret_as_int()
  }
  out
}

///|
fn float_of(bits : Int32) -> Float {
  Float::reinterpret_from_int(bits)
}

///|
fn floats_of(bits : Array[Int32]) -> Array[Float] {
  let out = Array::make(bits.length(), 0.0F)
  for i, b in bits {
    out[i] = Float::reinterpret_from_int(b)
  }
  out
}

///|
fn bytes_of(values : Array[Int32]) -> Bytes {
  let image = FixedArray::make(values.length(), b'\x00')
  for i, v in values {
    image[i] = v.to_byte()
  }
  Bytes::from_array(image)
}

///|
/// Fails on the first value whose bit pattern differs.
fn check_exact(
  c : Case,
  got : Array[Float],
  want : Array[Int32],
) -> Unit raise @tensor.Refused {
  if got.length() != want.length() {
    raise @tensor.Refused(
      "\{c.name}: \{got.length()} values, the reference has \{want.length()}",
    )
  }
  for i in 0..<want.length() {
    let bits = got[i].reinterpret_as_int()
    if bits != want[i] {
      raise @tensor.Refused(
        "\{c.name}: value \{i} is \{bits}, the reference has \{want[i]}",
      )
    }
  }
}

///|
/// Fails on the first value that is outside `abs + rel * |want|`.
fn check_close(
  c : Case,
  got : Array[Int32],
  want : Array[Int32],
  rel : Double,
  abs : Double,
) -> Unit raise @tensor.Refused {
  if got.length() != want.length() {
    raise @tensor.Refused(
      "\{c.name}: \{got.length()} values, the reference has \{want.length()}",
    )
  }
  for i in 0..<want.length() {
    let g = float_of(got[i]).to_double()
    let w = float_of(want[i]).to_double()
    let d = (g - w).abs()
    if d > abs + rel * w.abs() {
      raise @tensor.Refused(
        "\{c.name}: value \{i} is \{g}, the reference has \{w}, off by \{d}",
      )
    }
  }
}

///|
fn check_bytes(
  c : Case,
  got : FixedArray[Byte],
  want : Array[Int32],
) -> Unit raise @tensor.Refused {
  if got.length() != want.length() {
    raise @tensor.Refused(
      "\{c.name}: \{got.length()} bytes, the reference has \{want.length()}",
    )
  }
  for i in 0..<want.length() {
    if got[i].to_int() != want[i] {
      raise @tensor.Refused(
        "\{c.name}: byte \{i} is \{got[i].to_int()}, the reference has \{want[i]}",
      )
    }
  }
}
