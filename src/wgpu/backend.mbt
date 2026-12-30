// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// WebGPU / Vulkan execution backend for `moonggml`, dispatching compute
/// shaders via `@moontile/wgpu` (SPIR-V on native Vulkan, WGSL on web).
pub struct Wgpu {
  device : @moonwgpu.Device
  adapter_name : String
  tile : @tile_wgpu.WgpuBackend
  buffers : Array[(@tensor.Tensor, @moonwgpu.Buffer)]
}

///|
pub fn Wgpu::new(
  device : @moonwgpu.Device,
  adapter_name~ : String = "moonwgpu",
) -> Wgpu {
  let tile = @tile_wgpu.WgpuBackend::new(device, adapter_name~)
  { device, adapter_name, tile, buffers: [], }
}

///|
pub fn Wgpu::device(self : Wgpu) -> @moonwgpu.Device {
  self.device
}

///|
pub fn Wgpu::adapter_name(self : Wgpu) -> String {
  self.adapter_name
}

///|
fn Wgpu::find_buffer(self : Wgpu, tensor : @tensor.Tensor) -> @moonwgpu.Buffer? {
  for entry in self.buffers {
    if physical_equal(entry.0, tensor) {
      return Some(entry.1)
    }
  }
  None
}

///|
fn Wgpu::set_buffer(
  self : Wgpu,
  tensor : @tensor.Tensor,
  buf : @moonwgpu.Buffer,
) -> Unit {
  for i, entry in self.buffers {
    if physical_equal(entry.0, tensor) {
      self.buffers[i] = (tensor, buf)
      return
    }
  }
  self.buffers.push((tensor, buf))
}

///|
pub impl @backend.Backend for Wgpu with fn name(_self) {
  "wgpu"
}

///|
pub impl @backend.Backend for Wgpu with fn supports_op(_self, op) {
  match op {
    @graph.Add
    | @graph.Sub
    | @graph.Mul
    | @graph.Div
    | @graph.Scale(_)
    | @graph.Relu
    | @graph.MulMat
    | @graph.Cpy
    | @graph.Cont
    | @graph.View(_)
    | @graph.Reshape(_) => true
    @graph.FusedTile(spec) =>
      match spec.op {
        @kernel.Elementwise(_) | @kernel.Gemm(_) => true
        _ => false
      }
    _ => false
  }
}

///|
pub impl @backend.Backend for Wgpu with fn alloc(self, tensor) {
  let raw_len = tensor.byte_len()
  let size = if raw_len < 4 { 4 } else { raw_len }
  let buf = self.device.create_buffer(
    descriptor=@types.BufferDescriptor::new(
      size~,
      usage=@types.BufferUsages::storage() |
        @types.BufferUsages::copy_dst() |
        @types.BufferUsages::copy_src(),
    ),
  ) catch {
    err => raise @tensor.Refused(err.message())
  }
  self.set_buffer(tensor, buf)
  tensor.set_storage(WgpuStorage::new(buf~, byte_len=raw_len))
}

///|
pub impl @backend.Backend for Wgpu with fn upload(self, tensor, bytes) {
  let raw_len = tensor.byte_len()
  if bytes.length() != raw_len {
    raise @tensor.Refused(
      "\{tensor.name()} takes \{raw_len} bytes, \{bytes.length()} uploaded",
    )
  }
  let buf = match self.find_buffer(tensor) {
    Some(b) => b
    None => {
      self.alloc(tensor)
      match self.find_buffer(tensor) {
        Some(b) => b
        None => raise @tensor.Refused("failed to allocate Wgpu buffer")
      }
    }
  }
  self.device.queue().write_buffer(buffer=buf, offset=0, data=bytes) catch {
    err => raise @tensor.Refused(err.message())
  }
}

///|
pub impl @backend.Backend for Wgpu with fn read_back(self, tensor) {
  match self.find_buffer(tensor) {
    Some(buf) => {
      let raw_len = tensor.byte_len()
      let size = if raw_len < 4 { 4 } else { raw_len }
      let staging = self.device.create_buffer(
        descriptor=@types.BufferDescriptor::new(
          size~,
          usage=@types.BufferUsages::copy_dst() |
            @types.BufferUsages::map_read(),
        ),
      ) catch {
        err => raise @tensor.Refused(err.message())
      }
      let enc = self.device.create_command_encoder(label="moonggml_readback")
      enc.copy_buffer_to_buffer(
        source=buf,
        source_offset=0,
        destination=staging,
        destination_offset=0,
        size~,
      ) catch {
        err => raise @tensor.Refused(err.message())
      }
      let cmd = enc.finish() catch {
        err => raise @tensor.Refused(err.message())
      }
      self.device.queue().submit(command_buffers=[cmd]) catch {
        err => raise @tensor.Refused(err.message())
      }
      staging.map_read() catch {
        err => raise @tensor.Refused(err.message())
      }
      let mapped = staging.get_mapped_range() catch {
        err => raise @tensor.Refused(err.message())
      }
      staging.unmap()
      if raw_len == size {
        mapped
      } else {
        mapped[:raw_len].to_owned()
      }
    }
    None => tensor.bytes()
  }
}

///|
fn decode_f32_doubles(
  bytes : Bytes,
  count : Int32,
) -> Array[Double] raise @tensor.Refused {
  let cur = @slice.Cursor::of(bytes[:])
  let out = Array::make(count, 0.0)
  for i in 0..<count {
    let v = cur.read_f32(order=@fixed.Little) catch {
      err => raise @tensor.Refused(Show::to_string(err))
    }
    out[i] = v.to_double()
  }
  out
}

///|
fn encode_doubles_f32(vals : Array[Double], count : Int32) -> Bytes {
  let buf = @slice.MutByteSlice::alloc(count * 4) catch { _ => return b"" }
  for i in 0..<count {
    buf.put_f32(i * 4, Float::from_double(vals[i]), order=@fixed.Little) catch {
      _ => ()
    }
  }
  buf.to_bytes()
}

///|
fn Wgpu::read_doubles(
  self : Wgpu,
  tensor : @tensor.Tensor,
) -> Array[Double] raise @tensor.Refused {
  let raw = self.read_back(tensor)
  if tensor.dtype() == @tensor.F32 {
    decode_f32_doubles(raw, tensor.n_elements())
  } else {
    let unpacked = @quant.dequantize_row(
      dtype=tensor.dtype(),
      image=raw.to_fixedarray(),
      n=tensor.n_elements(),
    )
    Array::makei(unpacked.length(), fn(i) { unpacked[i].to_double() })
  }
}

///|
fn Wgpu::write_doubles(
  self : Wgpu,
  tensor : @tensor.Tensor,
  vals : Array[Double],
) -> Unit raise @tensor.Refused {
  if tensor.storage() is None {
    self.alloc(tensor)
  }
  let raw = encode_doubles_f32(vals, tensor.n_elements())
  match self.find_buffer(tensor) {
    Some(_) => self.upload(tensor, raw)
    None => {
      // Host-backed destination if pre-allocated on host.
      let img = tensor.image()
      let d_off = tensor.byte_offset()
      for i in 0..<raw.length() {
        img[d_off + i] = raw[i]
      }
    }
  }
}

///|
pub impl @backend.Backend for Wgpu with fn compute(self, graph, slice) {
  let nodes = graph.nodes()
  for idx in slice.first()..<slice.last() {
    let node = nodes[idx]
    let src = node.src()
    let dst = node.dst()
    match node.op() {
      @graph.FusedTile(spec) => {
        let inputs : Array[Array[Double]] = []
        for s in src {
          inputs.push(self.read_doubles(s))
        }
        let outs = self.tile.execute(spec, inputs) catch {
          err => raise @tensor.Refused(Show::to_string(err))
        }
        self.write_doubles(dst, outs[0])
      }
      @graph.Add
      | @graph.Sub
      | @graph.Mul
      | @graph.Div
      | @graph.Relu
      | @graph.Scale(_) => {
        let eop = match node.op() {
          @graph.Add => @kernel.ElemOp::Add
          @graph.Sub => @kernel.Sub
          @graph.Mul => @kernel.Mul
          @graph.Div => @kernel.Div
          @graph.Relu => @kernel.Relu
          @graph.Scale(s) => @kernel.Scale(s.to_double())
          _ => @kernel.ElemOp::Add
        }
        let inputs : Array[Array[Double]] = []
        for s in src {
          inputs.push(self.read_doubles(s))
        }
        let n = dst.n_elements()
        let spec = @moontile.elementwise_spec(
          "wgpu_" + node.op().name(),
          eop,
          n,
          block=64,
        )
        let outs = self.tile.execute(spec, inputs) catch {
          err => raise @tensor.Refused(Show::to_string(err))
        }
        self.write_doubles(dst, outs[0])
      }
      @graph.MulMat => {
        let a_vals = self.read_doubles(src[0])
        let b_vals = self.read_doubles(src[1])
        let k = src[0].dim(0)
        let m = src[0].dim(1)
        let n = src[1].dim(1)
        let batch = src[1].n_elements() / (k * n)
        // Transpose a[k, m] into a_t[m, k] so moontile Gemm(m=n, n=m, k=k)
        // computes b[n, k] * a_t[k, m] -> out[n, m] (column-major [m, n]).
        let a_t = Array::make(m * k, 0.0)
        for i0 in 0..<m {
          for kk in 0..<k {
            a_t[kk * m + i0] = a_vals[i0 * k + kk]
          }
        }
        let spec = @moontile.gemm_spec(
          "wgpu_mul_mat",
          m=n,
          n=m,
          k~,
          block_m=1,
          block_n=1,
        )
        let all_out : Array[Double] = Array::make(batch * m * n, 0.0)
        for step in 0..<batch {
          let b_step = b_vals[step * k * n:(step + 1) * k * n].to_owned()
          let out_step = self.tile.execute(spec, [b_step, a_t]) catch {
            err => raise @tensor.Refused(Show::to_string(err))
          }
          let base = step * m * n
          for i in 0..<(m * n) {
            all_out[base + i] = out_step[0][i]
          }
        }
        self.write_doubles(dst, all_out)
      }
      @graph.RmsNorm(eps) => {
        let x_vals = self.read_doubles(src[0])
        let cols = dst.dim(0)
        let rows = dst.n_elements() / cols
        let ones = Array::make(cols, 1.0)
        let spec = @moontile.rmsnorm_spec(
          "wgpu_rms_norm",
          rows~,
          cols~,
          eps=eps.to_double(),
        )
        let outs = self.tile.execute(spec, [x_vals, ones]) catch {
          err => raise @tensor.Refused(Show::to_string(err))
        }
        self.write_doubles(dst, outs[0])
      }
      @graph.Cpy | @graph.Cont | @graph.View(_) | @graph.Reshape(_) => {
        let raw = self.read_back(src[0])
        if dst.storage() is None {
          self.alloc(dst)
        }
        self.upload(dst, raw)
      }
      _ =>
        raise @tensor.Refused(
          "wgpu backend does not support \{node.op().name()}",
        )
    }
  }
}

///|
pub extend Wgpu with @backend.Backend::{
  name,
  supports_op,
  alloc,
  upload,
  read_back,
  compute,
}
