// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A value in a graph: a type, up to four dimensions, the strides that walk
/// them, a name, and a handle on where the numbers are.
///
/// The strides are kept because a quantised row is measured in whole blocks and
/// because a device buffer may align rows; a caller reads them instead of
/// assuming the layout. Shapes are padded to four dimensions with ones, the way
/// the reference implementation does, so an operator never has to test the
/// rank.
pub struct Tensor {
  dtype : Dtype
  ne : Array[Int32]
  nb : Array[Int32]
  name : String
  mut storage : &Storage?
}

///|
/// A tensor with no numbers yet: the shape and type are checked, the strides
/// are derived, the storage is left for a backend to fill.
pub fn Tensor::new(
  dtype~ : Dtype,
  ne~ : Array[Int32],
  name~ : String = "",
) -> Tensor raise Refused {
  if ne.length() > 4 {
    raise Refused("a tensor has at most four dimensions, \{ne.length()} given")
  }
  if ne.is_empty() {
    raise Refused("a tensor has at least one dimension")
  }
  let shape = Array::make(4, 1)
  for i, n in ne {
    if n < 1 {
      raise Refused("dimension \{i} of \"\{name}\" is \{n}")
    }
    shape[i] = n
  }
  if dtype.is_quantized() && shape[0] % dtype.block_size() != 0 {
    raise Refused(
      "\{dtype} rows hold \{dtype.block_size()} elements each; \{shape[0]} does not fill one",
    )
  }
  let nb = Array::make(4, 0)
  let unit = dtype.block_bytes()
  nb[0] = unit
  nb[1] = if dtype.is_quantized() {
    unit * (shape[0] / dtype.block_size())
  } else {
    unit * shape[0]
  }
  nb[2] = nb[1] * shape[1]
  nb[3] = nb[2] * shape[2]
  { dtype, ne: shape, nb, name, storage: None, }
}

///|
/// A float tensor holding `data` in host memory.
pub fn Tensor::from_f32(
  ne~ : Array[Int32],
  data~ : Array[Float],
  name~ : String = "",
) -> Tensor raise Refused {
  let tensor = Tensor::new(dtype=F32, ne~, name~)
  if data.length() != tensor.n_elements() {
    raise Refused(
      "\{dims_text(ne)} holds \{tensor.n_elements()} values, \{data.length()} given",
    )
  }
  let image = FixedArray::make(tensor.byte_len(), b'\x00')
  for i, v in data {
    write_f32_at(image, i, v)
  }
  tensor.set_storage(HostStorage::of_image(image~))
  tensor
}

///|
/// A float tensor holding the values whose bit patterns are in `bits`. The
/// pattern is the value: nothing is rounded on the way in, so a test can name
/// the exact input a reference produced.
pub fn Tensor::from_f32_bits(
  ne~ : Array[Int32],
  bits~ : Array[Int32],
  name~ : String = "",
) -> Tensor raise Refused {
  let data = Array::make(bits.length(), 0.0F)
  for i, b in bits {
    data[i] = Float::reinterpret_from_int(b)
  }
  Tensor::from_f32(ne~, data~, name~)
}

///|
/// An integer tensor holding `data` in host memory.
pub fn Tensor::from_i32(
  ne~ : Array[Int32],
  data~ : Array[Int32],
  name~ : String = "",
) -> Tensor raise Refused {
  let tensor = Tensor::new(dtype=I32, ne~, name~)
  if data.length() != tensor.n_elements() {
    raise Refused(
      "\{dims_text(ne)} holds \{tensor.n_elements()} values, \{data.length()} given",
    )
  }
  let image = FixedArray::make(tensor.byte_len(), b'\x00')
  for i, v in data {
    write_i32_at(image, i, v)
  }
  tensor.set_storage(HostStorage::of_image(image~))
  tensor
}

///|
/// A tensor of any type over bytes the caller already has.
pub fn Tensor::of_bytes(
  dtype~ : Dtype,
  ne~ : Array[Int32],
  bytes~ : Bytes,
  name~ : String = "",
) -> Tensor raise Refused {
  Tensor::of_image(dtype~, ne~, image=bytes.to_fixedarray(), name~)
}

///|
/// A tensor of any type over an image the caller already has. The image is used
/// as it is, so a caller that fills it later fills the tensor.
pub fn Tensor::of_image(
  dtype~ : Dtype,
  ne~ : Array[Int32],
  image~ : FixedArray[Byte],
  name~ : String = "",
) -> Tensor raise Refused {
  let tensor = Tensor::new(dtype~, ne~, name~)
  if image.length() != tensor.byte_len() {
    raise Refused(
      "\{dtype}\{dims_text(ne)} takes \{tensor.byte_len()} bytes, \{image.length()} given",
    )
  }
  tensor.set_storage(HostStorage::of_image(image~))
  tensor
}

///|
/// A tensor over storage a backend allocated.
pub fn Tensor::with_storage(
  dtype~ : Dtype,
  ne~ : Array[Int32],
  storage~ : &Storage,
  name~ : String = "",
) -> Tensor raise Refused {
  let tensor = Tensor::new(dtype~, ne~, name~)
  tensor.set_storage(storage)
  tensor
}

///|
pub fn Tensor::dtype(self : Tensor) -> Dtype {
  self.dtype
}

///|
/// The four dimensions, padded with ones.
pub fn Tensor::ne(self : Tensor) -> Array[Int32] {
  self.ne.copy()
}

///|
/// The four strides, in bytes. The first stride is the size of one block for a
/// quantised tensor, so a row is `ne[0] / block_size` of them.
pub fn Tensor::nb(self : Tensor) -> Array[Int32] {
  self.nb.copy()
}

///|
pub fn Tensor::name(self : Tensor) -> String {
  self.name
}

///|
/// The name a later copy carries, for a graph that wants to point at the value
/// it was built from.
pub fn Tensor::with_name(self : Tensor, name~ : String) -> Tensor raise Refused {
  let tensor = Tensor::new(dtype=self.dtype, ne=self.ne, name~)
  match self.storage {
    Some(storage) => tensor.set_storage(storage)
    None => ()
  }
  tensor
}

///|
/// How many elements the tensor holds.
pub fn Tensor::n_elements(self : Tensor) -> Int32 {
  self.ne[0] * self.ne[1] * self.ne[2] * self.ne[3]
}

///|
/// How many bytes the tensor holds.
pub fn Tensor::byte_len(self : Tensor) -> Int32 {
  self.ne[3] * self.nb[3]
}

///|
pub fn Tensor::is_quantized(self : Tensor) -> Bool {
  self.dtype.is_quantized()
}

///|
pub fn Tensor::storage(self : Tensor) -> &Storage? {
  self.storage
}

///|
/// Points the tensor at storage. A backend calls this once it has allocated.
pub fn Tensor::set_storage(self : Tensor, storage : &Storage) -> Unit {
  self.storage = Some(storage)
}

///|
/// Drops the storage, so the numbers are gone but the shape is not.
pub fn Tensor::clear_storage(self : Tensor) -> Unit {
  self.storage = None
}

///|
/// The bytes, which only a tensor whose numbers are on the host has.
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
/// A copy of the bytes.
pub fn Tensor::bytes(self : Tensor) -> Bytes raise Refused {
  Bytes::from_array(self.image())
}

///|
/// The float at element `index`.
pub fn Tensor::f32_at(self : Tensor, index : Int32) -> Float raise Refused {
  let image = self.image()
  match self.dtype {
    F32 => read_f32_at(image, index)
    F16 => read_f16(image, index * 2)
    BF16 => bf16_to_f32(read_u16_le(image, index * 2))
    I32 => raise Refused("\{self.dtype} is not a float type")
    _ => raise Refused("\{self.dtype} is quantised; dequantise the row first")
  }
}

///|
/// The numbers as floats, in the order they are stored.
pub fn Tensor::to_f32(self : Tensor) -> Array[Float] raise Refused {
  let n = self.n_elements()
  let image = self.image()
  let out = Array::make(n, 0.0F)
  match self.dtype {
    F32 =>
      for i in 0..<n {
        out[i] = read_f32_at(image, i)
      }
    F16 =>
      for i in 0..<n {
        out[i] = read_f16(image, i * 2)
      }
    BF16 =>
      for i in 0..<n {
        out[i] = bf16_to_f32(read_u16_le(image, i * 2))
      }
    I32 =>
      for i in 0..<n {
        out[i] = Float::from_int(read_i32_at(image, i))
      }
    _ => raise Refused("\{self.dtype} is quantised; dequantise the rows first")
  }
  out
}

///|
/// The integers, in the order they are stored.
pub fn Tensor::to_i32(self : Tensor) -> Array[Int32] raise Refused {
  if self.dtype != I32 {
    raise Refused("\{self.dtype} is not an integer type")
  }
  let n = self.n_elements()
  let image = self.image()
  let out = Array::make(n, 0)
  for i in 0..<n {
    out[i] = read_i32_at(image, i)
  }
  out
}

///|
/// Whether the tensor is one contiguous run of blocks, which is the only layout
/// the kernels accept.
pub fn Tensor::is_contiguous(self : Tensor) -> Bool {
  let unit = if self.dtype.is_quantized() {
    self.dtype.block_bytes() * (self.ne[0] / self.dtype.block_size())
  } else {
    self.dtype.block_bytes() * self.ne[0]
  }
  self.nb[0] == self.dtype.block_bytes() &&
  self.nb[1] == unit &&
  self.nb[2] == self.nb[1] * self.ne[1] &&
  self.nb[3] == self.nb[2] * self.ne[2]
}

///|
/// What the tensor answers to in a log: type, shape and name.
pub impl Debug for Tensor with fn to_repr(self) {
  let dims = []
  for i, n in self.ne {
    if i > 0 {
      dims.push(", ")
    }
    dims.push(n.to_string())
  }
  Repr::literal("\{self.dtype}[\{dims.join("")}] \"\{self.name}\"")
}

///|
/// The shape as it is written in a log: `2x3x128`, trailing ones left off.
pub fn Tensor::shape_text(self : Tensor) -> String {
  dims_text(self.ne)
}

///|
fn dims_text(ne : Array[Int32]) -> String {
  let last = if ne.length() == 0 {
    0
  } else {
    let mut last = 0
    for i, n in ne {
      if n > 1 {
        last = i
      }
    }
    last
  }
  let parts = []
  for i in 0..<=last {
    if i > 0 {
      parts.push("x")
    }
    parts.push(ne[i].to_string())
  }
  parts.join("")
}
