// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
struct CorpusCase {
  name : String
  kind : String
  dtype : @tensor.Dtype
  ne : Array[Int32]
  src : Array[Int32]
  src1 : Array[Int32]
  raw : Array[Int32]
  aux : Array[Int32]
  shape : Array[Int32]
  ids : Array[Int32]
  param : Array[Int32]
  mask : Array[Int32]
  out : Array[Int32]
  ints : Array[Int32]
  out_bytes : Array[Int32]
}

///|
fn json_ints(obj : Map[String, Json], key : String) -> Array[Int32] {
  match obj.get(key) {
    Some(Array(items)) => {
      let out = Array::make(items.length(), 0)
      for i, item in items {
        match item {
          Number(n, ..) => out[i] = n.to_int()
          _ => ()
        }
      }
      out
    }
    _ => []
  }
}

///|
fn json_str(obj : Map[String, Json], key : String) -> String {
  match obj.get(key) {
    Some(String(s)) => s
    _ => ""
  }
}

///|
fn parse_dtype(name : String) -> @tensor.Dtype raise @tensor.Refused {
  match name {
    "F32" => @tensor.F32
    "F16" => @tensor.F16
    "BF16" => @tensor.BF16
    "I32" => @tensor.I32
    "Q4_0" => @tensor.Q4_0
    "Q4_1" => @tensor.Q4_1
    "Q5_0" => @tensor.Q5_0
    "Q5_1" => @tensor.Q5_1
    "Q8_0" => @tensor.Q8_0
    "Q2_K" => @tensor.Q2_K
    "Q3_K" => @tensor.Q3_K
    "Q4_K" => @tensor.Q4_K
    "Q5_K" => @tensor.Q5_K
    "Q6_K" => @tensor.Q6_K
    _ => raise @tensor.Refused("unknown corpus dtype: \{name}")
  }
}

///|
async fn load_corpus() -> Array[CorpusCase] {
  let raw_text = @fs.read_file("tests/fixtures/corpus.json").text()
  let parsed = @json.parse(raw_text)
  let root = match parsed {
    Object(m) => m
    _ => raise @tensor.Refused("corpus fixture root must be a JSON object")
  }
  let items = match root.get("cases") {
    Some(Array(arr)) => arr
    _ => raise @tensor.Refused("corpus fixture missing 'cases' array")
  }
  let cases = Array(capacity=items.length())
  for item in items {
    let obj = match item {
      Object(m) => m
      _ => continue
    }
    cases.push({
      name: json_str(obj, "name"),
      kind: json_str(obj, "kind"),
      dtype: parse_dtype(json_str(obj, "dtype")),
      ne: json_ints(obj, "ne"),
      src: json_ints(obj, "src"),
      src1: json_ints(obj, "src1"),
      raw: json_ints(obj, "raw"),
      aux: json_ints(obj, "aux"),
      shape: json_ints(obj, "shape"),
      ids: json_ints(obj, "ids"),
      param: json_ints(obj, "param"),
      mask: json_ints(obj, "mask"),
      out: json_ints(obj, "out"),
      ints: json_ints(obj, "ints"),
      out_bytes: json_ints(obj, "out_bytes"),
    })
  }
  cases
}

///|
async test "reference corpus replays on vector path" {
  replay_all(load_corpus(), true)
}

///|
async test "reference corpus replays on scalar path" {
  replay_all(load_corpus(), false)
}

///|
fn replay_all(
  all : Array[CorpusCase],
  vector : Bool,
) -> Unit raise @tensor.Refused {
  if all.length() < 60 {
    raise @tensor.Refused(
      "corpus has \{all.length()} cases; expected at least 60",
    )
  }
  for c in all {
    replay(c, vector)
  }
}

///|
fn replay_unary(
  c : CorpusCase,
  vector : Bool,
  shape : Array[Int32],
  op : (@graph.Ctx, @tensor.Tensor) -> @tensor.Tensor raise @tensor.Refused,
  rel : Double,
  abs : Double,
) -> Unit raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  let out = op(ctx, @tensor.Tensor::from_f32_bits(ne=shape, bits=c.src))
  run_graph(ctx, out, vector)
  check_close(c, bits_of(out), c.out, rel, abs)
}

///|
fn replay_binary(
  c : CorpusCase,
  vector : Bool,
  op : (@graph.Ctx, @tensor.Tensor, @tensor.Tensor) -> @tensor.Tensor raise @tensor.Refused,
  rel : Double,
  abs : Double,
) -> Unit raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
  let b = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src1)
  let out = op(ctx, a, b)
  run_graph(ctx, out, vector)
  check_close(c, bits_of(out), c.out, rel, abs)
}

///|
fn replay(c : CorpusCase, vector : Bool) -> Unit raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  match c.kind {
    "Dequantize" => {
      let table = @tensor.Tensor::of_bytes(
        dtype=c.dtype,
        ne=c.ne,
        bytes=bytes_of(c.raw),
      )
      check_exact(
        c,
        @quant.dequantize_row(dtype=c.dtype, image=table.image(), n=c.ne[0]),
        c.out,
      )
    }
    "Quantize" => {
      let image = FixedArray::make(c.out_bytes.length(), b'\x00')
      @quant.quantize_into(dtype=c.dtype, values=floats_of(c.src)[:], image~)
      check_bytes(c, image, c.out_bytes)
    }
    "MulMat" => {
      let a = input_tensor(c, [c.shape[0], c.shape[1]])
      let b = @tensor.Tensor::from_f32_bits(
        ne=[c.shape[0], c.shape[2]],
        bits=c.src1,
      )
      let out = ctx.mul_mat(a, b)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 1.0e-4, 1.0e-6)
    }
    "GetRows" => {
      let table = input_tensor(c, c.shape)
      let ids = @tensor.Tensor::from_i32(ne=[c.ids.length()], data=c.ids)
      let out = ctx.get_rows(table, ids)
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 0.0, 0.0)
    }
    "Add" => replay_binary(c, vector, (g, a, b) => g.add(a, b), 0.0, 0.0)
    "Mul" => replay_binary(c, vector, (g, a, b) => g.mul(a, b), 0.0, 0.0)
    "Scale" =>
      replay_unary(
        c,
        vector,
        c.ne,
        (g, a) => g.scale(a, scale=f32(c.param[0])),
        0.0,
        0.0,
      )
    "RmsNorm" =>
      replay_unary(
        c,
        vector,
        c.ne,
        (g, a) => g.rms_norm(a, eps=f32(c.param[0])),
        1.0e-5,
        1.0e-6,
      )
    "Norm" =>
      replay_unary(
        c,
        vector,
        c.ne,
        (g, a) => g.norm(a, eps=f32(c.param[0])),
        1.0e-5,
        1.0e-6,
      )
    "SoftMax" => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
      let out = if c.mask.length() > 0 {
        let mask = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.mask)
        ctx.soft_max(a, mask~, scale=f32(c.param[0]))
      } else {
        ctx.soft_max(a, scale=f32(c.param[0]))
      }
      run_graph(ctx, out, vector)
      check_close(c, bits_of(out), c.out, 1.0e-5, 1.0e-7)
    }
    "Silu" => replay_unary(c, vector, c.ne, (g, a) => g.silu(a), 1.0e-5, 1.0e-7)
    "Gelu" => replay_unary(c, vector, c.ne, (g, a) => g.gelu(a), 5.0e-3, 1.0e-5)
    "SwiGlu" =>
      replay_binary(c, vector, (g, a, b) => g.swiglu(a, b), 1.0e-5, 1.0e-7)
    "Cpy" => replay_unary(c, vector, c.ne, (g, a) => g.cpy(a), 0.0, 0.0)
    "Cont" => replay_unary(c, vector, c.ne, (g, a) => g.cont(a), 0.0, 0.0)
    "Permute" =>
      replay_unary(
        c,
        vector,
        c.shape,
        (g, a) => g.permute(a, axes=c.aux),
        0.0,
        0.0,
      )
    "Transpose" =>
      replay_unary(c, vector, c.shape, (g, a) => g.transpose(a), 0.0, 0.0)
    "View" =>
      replay_unary(c, vector, c.shape, (g, a) => g.view(a, ne=c.ne), 0.0, 0.0)
    "Reshape" =>
      replay_unary(
        c,
        vector,
        c.shape,
        (g, a) => g.reshape(a, ne=c.ne),
        0.0,
        0.0,
      )
    "ArgMax" => {
      let a = @tensor.Tensor::from_f32_bits(ne=c.shape, bits=c.src)
      let out = ctx.argmax(a)
      run_graph(ctx, out, vector)
      let got = out.to_i32()
      for i in 0..<c.ints.length() {
        if got[i] != c.ints[i] {
          raise @tensor.Refused(
            "\{c.name}: argmax row \{i} is \{got[i]}, reference has \{c.ints[i]}",
          )
        }
      }
    }
    "Rope" => replay_rope(c, vector, @graph.Norm)
    "RopeNeoX" => replay_rope(c, vector, @graph.NeoX)
    _ => raise @tensor.Refused("unknown corpus kind: \{c.kind}")
  }
}

///|
fn replay_rope(
  c : CorpusCase,
  vector : Bool,
  mode : @graph.RopeMode,
) -> Unit raise @tensor.Refused {
  let cfg : @graph.Rope = {
    n_dims: c.aux[0],
    mode,
    freq_base: f32(c.param[0]),
    freq_scale: f32(c.param[1]),
    ext_factor: f32(c.param[2]),
    attn_factor: f32(c.param[3]),
    beta_fast: f32(c.param[4]),
    beta_slow: f32(c.param[5]),
    n_ctx_orig: c.aux[1],
  }
  let ctx = @graph.Ctx::new()
  let a = @tensor.Tensor::from_f32_bits(ne=c.ne, bits=c.src)
  let positions = @tensor.Tensor::from_i32(ne=[c.ids.length()], data=c.ids)
  let out = ctx.rope(a, positions, rope=cfg)
  run_graph(ctx, out, vector)
  check_close(c, bits_of(out), c.out, 1.0e-5, 1.0e-6)
}

///|
fn input_tensor(
  c : CorpusCase,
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
  @sched.Sched::fresh(backends=[backend]).compute(graph=ctx.graph())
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
fn f32(bits : Int32) -> Float {
  Float::reinterpret_from_int(bits)
}

///|
fn floats_of(bits : Array[Int32]) -> Array[Float] {
  Array::makei(bits.length(), i => f32(bits[i]))
}

///|
fn bytes_of(values : Array[Int32]) -> Bytes {
  Bytes::from_array(
    FixedArray::makei(values.length(), i => values[i].to_byte()),
  )
}

///|
fn check_exact(
  c : CorpusCase,
  got : Array[Float],
  want : Array[Int32],
) -> Unit raise @tensor.Refused {
  if got.length() != want.length() {
    raise @tensor.Refused(
      "\{c.name}: \{got.length()} values, reference has \{want.length()}",
    )
  }
  for i in 0..<want.length() {
    let bits = got[i].reinterpret_as_int()
    if bits != want[i] {
      raise @tensor.Refused(
        "\{c.name}: value \{i} is \{bits}, reference has \{want[i]}",
      )
    }
  }
}

///|
fn check_close(
  c : CorpusCase,
  got : Array[Int32],
  want : Array[Int32],
  rel : Double,
  abs : Double,
) -> Unit raise @tensor.Refused {
  if got.length() != want.length() {
    raise @tensor.Refused(
      "\{c.name}: \{got.length()} values, reference has \{want.length()}",
    )
  }
  for i in 0..<want.length() {
    let g = f32(got[i]).to_double()
    let w = f32(want[i]).to_double()
    let d = (g - w).abs()
    if d > abs + rel * w.abs() {
      raise @tensor.Refused(
        "\{c.name}: value \{i} is \{g}, reference has \{w}, off by \{d}",
      )
    }
  }
}

///|
fn check_bytes(
  c : CorpusCase,
  got : FixedArray[Byte],
  want : Array[Int32],
) -> Unit raise @tensor.Refused {
  if got.length() != want.length() {
    raise @tensor.Refused(
      "\{c.name}: \{got.length()} bytes, reference has \{want.length()}",
    )
  }
  for i in 0..<want.length() {
    if got[i].to_int() != want[i] {
      raise @tensor.Refused(
        "\{c.name}: byte \{i} is \{got[i].to_int()}, reference has \{want[i]}",
      )
    }
  }
}
