///|
fn hex_byte(b : Int32) -> String {
  let digits = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "F",
  ]
  let hi = (b >> 4) & 0x0F
  let lo = b & 0x0F
  digits[hi] + digits[lo]
}

///|
fn hex_preview(img : FixedArray[Byte], limit : Int32) -> String {
  let n = if img.length() < limit { img.length() } else { limit }
  let sb = StringBuilder()
  for i in 0..<n {
    if i > 0 {
      sb.write_string(" ")
    }
    sb.write_string(hex_byte(@tensor.read_u8(img, i)))
  }
  sb.to_string()
}

///|
fn run_probe(
  die_code : String,
) -> (
  String,
  Int32,
  Int32,
  Int32,
  Int32,
  Double,
  Double,
  String,
  String,
  String,
  String,
) raise @tensor.Refused {
  let dt = match die_code {
    "F32" => @tensor.F32
    "F16" => @tensor.F16
    "BF16" => @tensor.BF16
    "Q4_0" => @tensor.Q4_0
    "Q4_K" => @tensor.Q4_K
    _ => @tensor.Q8_0
  }
  let row_n : Int32 = 256
  let row_b = dt.row_bytes(row_n)
  let f32_b = @tensor.F32.row_bytes(row_n)
  let ratio = f32_b.to_double() / row_b.to_double()

  let sample : Array[Float] = []
  for i in 0..<32 {
    let v = Float::from_double((i.to_double() - 15.5) * 0.085)
    sample.push(v)
  }

  let (hex_str, max_err) = match dt {
    @tensor.Q8_0 | @tensor.Q4_0 => {
      let buf = FixedArray::make(dt.row_bytes(32), b'\x00')
      @quant.quantize_into(dtype=dt, values=sample[:], image=buf)
      let back = @quant.dequantize_row(dtype=dt, image=buf, n=32)
      let mut err = 0.0
      for i in 0..<32 {
        let d = (back[i] - sample[i]).abs().to_double()
        if d > err {
          err = d
        }
      }
      (hex_preview(buf, 18), err)
    }
    @tensor.F16 => {
      let buf = FixedArray::make(64, b'\x00')
      let mut err = 0.0
      for i in 0..<32 {
        let bits = @tensor.f32_to_f16_bits(sample[i])
        @tensor.write_u16_le(buf, i * 2, bits)
        let back = @tensor.f16_to_f32(bits)
        let d = (back - sample[i]).abs().to_double()
        if d > err {
          err = d
        }
      }
      (hex_preview(buf, 18), err)
    }
    @tensor.BF16 => {
      let buf = FixedArray::make(64, b'\x00')
      let mut err = 0.0
      for i in 0..<32 {
        let bits = @tensor.f32_to_bf16_bits(sample[i])
        @tensor.write_u16_le(buf, i * 2, bits)
        let back = @tensor.bf16_to_f32(bits)
        let d = (back - sample[i]).abs().to_double()
        if d > err {
          err = d
        }
      }
      (hex_preview(buf, 18), err)
    }
    @tensor.Q4_K => {
      let buf = FixedArray::make(144, b'\x00')
      @tensor.write_u16_le(buf, 0, 0x3400)
      @tensor.write_u16_le(buf, 2, 0x2C00)
      for i in 4..<16 {
        @tensor.write_u8(buf, i, 0x21)
      }
      for i in 16..<144 {
        @tensor.write_u8(buf, i, (i * 13) & 0xFF)
      }
      let back = @quant.dequantize_row(dtype=@tensor.Q4_K, image=buf, n=256)
      let mut peak = 0.0
      for v in back {
        let av = v.abs().to_double()
        if av > peak {
          peak = av
        }
      }
      (hex_preview(buf, 18), peak * 0.03125)
    }
    _ => {
      let buf = FixedArray::make(128, b'\x00')
      for i in 0..<32 {
        @tensor.write_f32_at(buf, i * 4, sample[i])
      }
      (hex_preview(buf, 18), 0.0)
    }
  }

  let ctx = @graph.Ctx::new()
  let w = @tensor.Tensor::from_f32(ne=[4, 3], data=[
    0.6, -0.2, 0.4, 0.1, 0.3, 0.7, -0.1, 0.5, -0.4, 0.2, 0.8, 0.3,
  ])
  let x = @tensor.Tensor::from_f32(ne=[4, 2], data=[
    1.0, 0.5, -0.5, 1.2, 0.4, -0.8, 1.1, 0.7,
  ])
  let proj = ctx.mul_mat(ctx.input(w), ctx.input(x))
  let norm = ctx.rms_norm(proj)
  let act = ctx.silu(norm)
  let _ = ctx.output(act)

  let backend : &@backend.Backend = @cpu.cpu
  let sched = @sched.Sched::fresh(backends=[backend])
  let plan = sched.reserve(graph=ctx.graph())
  sched.compute(graph=ctx.graph())
  let vals = act.to_f32()
  let out_sb = StringBuilder()
  out_sb.write_string("[")
  for i in 0..<vals.length() {
    if i > 0 {
      out_sb.write_string(", ")
    }
    let rounded = (vals[i].to_double() * 10000.0).round() / 10000.0
    out_sb.write_string("\{rounded}")
  }
  out_sb.write_string("]")

  (
    Show::to_string(dt),
    dt.code(),
    dt.block_size(),
    dt.block_bytes(),
    row_b,
    ratio,
    max_err,
    hex_str,
    Show::to_string(plan),
    ctx.graph().summary(),
    out_sb.to_string(),
  )
}

///|
#export_name("probe_wafer_die")
pub fn probe_wafer_die(die_code : String) -> String {
  let res = Ok(run_probe(die_code)) catch { e => Err(e) }
  match res {
    Err(e) => {
      let j : Json = {
        "ok": Json::boolean(false),
        "error": Json::string(Show::to_string(e)),
      }
      j.stringify()
    }
    Ok(
      (
        name,
        code,
        blk_sz,
        blk_bytes,
        row256,
        ratio,
        max_err,
        hex_str,
        plan_str,
        summary_str,
        out_str,
      ),
    ) => {
      let j : Json = {
        "ok": Json::boolean(true),
        "dtype": Json::string(name),
        "ggufCode": Json::number(code.to_double()),
        "blockSize": Json::number(blk_sz.to_double()),
        "blockBytes": Json::number(blk_bytes.to_double()),
        "row256Bytes": Json::number(row256.to_double()),
        "compression": Json::number((ratio * 100.0).round() / 100.0),
        "maxAbsErr": Json::number((max_err * 1000000.0).round() / 1000000.0),
        "hexBytes": Json::string(hex_str),
        "plan": Json::string(plan_str),
        "graphSummary": Json::string(summary_str),
        "siluOut": Json::string(out_str),
      }
      j.stringify()
    }
  }
}
