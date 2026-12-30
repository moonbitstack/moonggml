// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
fn list_text(values : Array[Float]) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  for i in 0..<values.length() {
    if i > 0 {
      sb.write_string(", ")
    }
    let rounded = (values[i].to_double() * 100000.0).round() / 100000.0
    sb.write_string("\{rounded}")
  }
  sb.write_string("]")
  sb.to_string()
}

///|
fn dtype_of(die_code : String) -> @tensor.Dtype {
  match die_code {
    "F32" => @tensor.F32
    "F16" => @tensor.F16
    "BF16" => @tensor.BF16
    "Q4_0" => @tensor.Q4_0
    "Q4_K" => @tensor.Q4_K
    _ => @tensor.Q8_0
  }
}

///|
/// Packs one row of 32 values into the block layout of `dt` and measures how far
/// a round trip moves each value. The float formats carry the values themselves,
/// so their error is zero and the measurement is the byte layout alone.
fn block_image(
  dt : @tensor.Dtype,
  sample : Array[Float],
) -> (String, Double, String, Array[Float]) raise @tensor.Refused {
  match dt {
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
      (hex_preview(buf, 18), err, "roundtrip", back)
    }
    @tensor.F16 => {
      let buf = FixedArray::make(64, b'\x00')
      let sl = @slice.MutByteSlice::of(buf)
      let mut err = 0.0
      let back : Array[Float] = []
      for i in 0..<32 {
        let h = @fp.F16::of_f32(sample[i])
        let bits = h.to_bits().reinterpret_as_int()
        sl.put_u16(i * 2, bits & 0xFFFF, order=@fixed.Little) catch {
          _ => ()
        }
        let value = h.to_f32()
        back.push(value)
        let d = (value - sample[i]).abs().to_double()
        if d > err {
          err = d
        }
      }
      (hex_preview(buf, 18), err, "roundtrip", back)
    }
    @tensor.BF16 => {
      let buf = FixedArray::make(64, b'\x00')
      let sl = @slice.MutByteSlice::of(buf)
      let mut err = 0.0
      let back : Array[Float] = []
      for i in 0..<32 {
        let h = @fp.Bf16::of_f32(sample[i])
        let bits = h.to_bits().reinterpret_as_int()
        sl.put_u16(i * 2, bits & 0xFFFF, order=@fixed.Little) catch {
          _ => ()
        }
        let value = h.to_f32()
        back.push(value)
        let d = (value - sample[i]).abs().to_double()
        if d > err {
          err = d
        }
      }
      (hex_preview(buf, 18), err, "roundtrip", back)
    }
    @tensor.Q4_K => {
      let buf = FixedArray::make(144, b'\x00')
      let sl = @slice.MutByteSlice::of(buf)
      sl.put_u16(0, 0x3400, order=@fixed.Little) catch {
        _ => ()
      }
      sl.put_u16(2, 0x2C00, order=@fixed.Little) catch {
        _ => ()
      }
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
      // A K-block carries a six-bit sub-scale that a hand-filled block cannot
      // reproduce, so the reported figure is the largest value it unpacks to.
      (hex_preview(buf, 18), peak * 0.03125, "peak", back[:32].to_owned())
    }
    _ => {
      let buf = FixedArray::make(128, b'\x00')
      for i in 0..<32 {
        @tensor.write_f32_at(buf, i, sample[i])
      }
      (hex_preview(buf, 18), 0.0, "roundtrip", sample)
    }
  }
}

///|
fn block_values_json(values : Array[Float]) -> Array[Json] {
  let out : Array[Json] = []
  for value in values {
    out.push(Json::number((value.to_double() * 100000.0).round() / 100000.0))
  }
  out
}

///|
fn probe_json(die_code : String) -> Json raise @tensor.Refused {
  let dt = dtype_of(die_code)
  let row_n : Int32 = 256
  let row_b = dt.row_bytes(row_n)
  let f32_b = @tensor.F32.row_bytes(row_n)
  let ratio = f32_b.to_double() / row_b.to_double()

  let sample : Array[Float] = []
  for i in 0..<32 {
    sample.push(Float::from_double((i.to_double() - 15.5) * 0.085))
  }
  let (hex_str, max_err, err_kind, block_values) = block_image(dt, sample)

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

  let slots : Array[Json] = []
  let nodes = ctx.graph().nodes()
  let mut index = 0
  for slot in plan.slots() {
    let tensor = slot.tensor
    let name = if index < nodes.length() {
      "\{nodes[index].op().name()} · \{tensor.shape_text()}"
    } else {
      tensor.shape_text()
    }
    slots.push({
      "name": Json::string(name),
      "bytes": Json::number(slot.bytes.to_double()),
      "first": Json::number(slot.first.to_double()),
      "last": Json::number(slot.last.to_double()),
    })
    index = index + 1
  }

  sched.compute(graph=ctx.graph())
  let out = act.to_f32()

  // A second graph turns a pair of tokens by their position, which is the other
  // half of what a transformer step asks the CPU backend to do.
  let rctx = @graph.Ctx::new()
  let rx = @tensor.Tensor::from_f32(ne=[4, 1, 2], data=[
    1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
  ])
  let pos = @tensor.Tensor::from_i32(ne=[2], data=[0, 1])
  let turned = rctx.rope(rctx.input(rx), rctx.input(pos))
  let _ = rctx.output(turned)
  let rsched = @sched.Sched::fresh(backends=[backend])
  let _ = rsched.reserve(graph=rctx.graph())
  rsched.compute(graph=rctx.graph())

  {
    "ok": Json::boolean(true),
    "dtype": Json::string(Show::to_string(dt)),
    "ggufCode": Json::number(dt.code().to_double()),
    "blockSize": Json::number(dt.block_size().to_double()),
    "blockBytes": Json::number(dt.block_bytes().to_double()),
    "row256Bytes": Json::number(row_b.to_double()),
    "compression": Json::number((ratio * 100.0).round() / 100.0),
    "maxAbsErr": Json::number((max_err * 1000000.0).round() / 1000000.0),
    "errKind": Json::string(err_kind),
    "hexBytes": Json::string(hex_str),
    "blockValues": Json::array(block_values_json(block_values)),
    "plan": Json::string(Show::to_string(plan)),
    "peakBytes": Json::number(plan.peak_bytes().to_double()),
    "graphSummary": Json::string(ctx.graph().summary()),
    "steps": Json::number(ctx.graph().len().to_double()),
    "slots": Json::array(slots),
    "siluOut": Json::string(list_text(out)),
    "ropeSummary": Json::string(
      "rope · \{turned.shape_text()} · \{list_text(turned.to_f32())}",
    ),
  }
}

///|
#export_name("probe_wafer_die")
pub fn probe_wafer_die(die_code : String) -> String {
  let answer = Ok(probe_json(die_code)) catch { e => Err(e) }
  match answer {
    Err(e) =>
      (
        {
          "ok": Json::boolean(false),
          "error": Json::string(Show::to_string(e)),
        } : Json).stringify()
    Ok(body) => body.stringify()
  }
}
