// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The backing host image, if this tensor lives on the host.
pub fn Tensor::image(self : Tensor) -> FixedArray[Byte] raise Refused {
  match self.storage {
    None =>
      raise Refused(
        "tensor \"\{self.name}\" has no storage; it has not run yet",
      )
    Some(storage) =>
      match storage.host_image() {
        Some(image) => image
        None =>
          raise Refused(
            "tensor \"\{self.name}\" is on a device; read it back through its backend",
          )
      }
  }
}

///|
/// A contiguous copy of the tensor's bytes.
pub fn Tensor::bytes(self : Tensor) -> Bytes raise Refused {
  if self.is_contiguous() {
    let img = self.image()
    let len = self.byte_len()
    if self.byte_offset == 0 && len == img.length() {
      Bytes::from_array(img)
    } else {
      let out = FixedArray::make(len, b'\x00')
      for i in 0..<len {
        out[i] = img[self.byte_offset + i]
      }
      Bytes::from_array(out)
    }
  } else {
    self.materialize().bytes()
  }
}

///|
/// The float at logical element `index`.
pub fn Tensor::f32_at(self : Tensor, index : Int32) -> Float raise Refused {
  let image = self.image()
  let byte_at = if self.is_contiguous() {
    self.byte_offset + index * self.dtype.block_bytes()
  } else {
    self.strided_byte_offset(index)
  }
  match self.dtype {
    F32 => read_f32_at(image, byte_at / 4)
    F16 => {
      let bits = @slice.MutByteSlice::of(image).get_u16(
        byte_at,
        order=@fixed.Little,
      ) catch {
        _ => 0
      }
      @fp.F16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
    }
    BF16 => {
      let bits = @slice.MutByteSlice::of(image).get_u16(
        byte_at,
        order=@fixed.Little,
      ) catch {
        _ => 0
      }
      @fp.Bf16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
    }
    I32 => raise Refused("\{self.dtype} is not a float type")
    _ => raise Refused("\{self.dtype} is quantised; dequantise the row first")
  }
}

///|
/// The numbers as floats, in logical row-major order (honouring views and offsets).
pub fn Tensor::to_f32(self : Tensor) -> Array[Float] raise Refused {
  let n = self.n_elements()
  let image = self.image()
  let sl = @slice.MutByteSlice::of(image)
  let out = Array::make(n, 0.0F)
  let contig = self.is_contiguous()
  match self.dtype {
    F32 =>
      for i in 0..<n {
        let byte_at = if contig {
          self.byte_offset + i * 4
        } else {
          self.strided_byte_offset(i)
        }
        out[i] = read_f32_at(image, byte_at / 4)
      }
    F16 =>
      for i in 0..<n {
        let byte_at = if contig {
          self.byte_offset + i * 2
        } else {
          self.strided_byte_offset(i)
        }
        let bits = sl.get_u16(byte_at, order=@fixed.Little) catch { _ => 0 }
        out[i] = @fp.F16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
      }
    BF16 =>
      for i in 0..<n {
        let byte_at = if contig {
          self.byte_offset + i * 2
        } else {
          self.strided_byte_offset(i)
        }
        let bits = sl.get_u16(byte_at, order=@fixed.Little) catch { _ => 0 }
        out[i] = @fp.Bf16::from_bits(bits.reinterpret_as_uint() & 0xFFFFU).to_f32()
      }
    I32 =>
      for i in 0..<n {
        let byte_at = if contig {
          self.byte_offset + i * 4
        } else {
          self.strided_byte_offset(i)
        }
        out[i] = Float::from_int(read_i32_at(image, byte_at / 4))
      }
    _ => raise Refused("\{self.dtype} is quantised; dequantise the rows first")
  }
  out
}

///|
/// The integers, in logical order.
pub fn Tensor::to_i32(self : Tensor) -> Array[Int32] raise Refused {
  if self.dtype != I32 {
    raise Refused("\{self.dtype} is not an integer type")
  }
  let n = self.n_elements()
  let image = self.image()
  let out = Array::make(n, 0)
  let contig = self.is_contiguous()
  for i in 0..<n {
    let byte_at = if contig {
      self.byte_offset + i * 4
    } else {
      self.strided_byte_offset(i)
    }
    out[i] = read_i32_at(image, byte_at / 4)
  }
  out
}
