// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A value in a graph: a type, an arbitrary-rank N-dimensional shape, byte
/// strides (including zero strides for zero-copy broadcasts), a byte offset into
/// shared/donated storage, a name, and a handle on where the numbers live.
pub struct Tensor {
  dtype : Dtype
  shape : Dims
  strides : Dims
  mut byte_offset : Int32
  name : String
  mut donated : Bool
  mut storage : &Storage?
}

///|
fn contiguous_strides(dtype : Dtype, shape : Dims) -> Dims {
  let rank = shape.rank()
  let nb = Array::make(rank, 0)
  let unit = dtype.block_bytes()
  nb[0] = unit
  if rank > 1 {
    nb[1] = if dtype.is_quantized() {
      unit * (shape.get(0) / dtype.block_size())
    } else {
      unit * shape.get(0)
    }
    for i in 2..<rank {
      nb[i] = nb[i - 1] * shape.get(i - 1)
    }
  }
  Dims::of(nb)
}

///|
/// A tensor with no numbers yet: the shape and type are checked, the strides
/// are derived, and the storage is left for a backend to fill.
pub fn Tensor::new(
  dtype~ : Dtype,
  ne~ : Array[Int32],
  name~ : String = "",
) -> Tensor raise Refused {
  if ne.is_empty() {
    raise Refused("a tensor has at least one dimension")
  }
  for i, n in ne {
    if n < 1 {
      raise Refused("dimension \{i} of \"\{name}\" is \{n}")
    }
  }
  if dtype.is_quantized() && ne[0] % dtype.block_size() != 0 {
    raise Refused(
      "\{dtype} rows hold \{dtype.block_size()} elements each; \{ne[0]} does not fill one",
    )
  }
  let shape = Dims::of(ne)
  let strides = contiguous_strides(dtype, shape)
  {
    dtype,
    shape,
    strides,
    byte_offset: 0,
    name,
    donated: false,
    storage: None,
  }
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
/// A float tensor holding the values whose bit patterns are in `bits`.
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
/// Number of dimensions of this tensor.
pub fn Tensor::ndim(self : Tensor) -> Int32 {
  self.shape.rank()
}

///|
/// Extent along `axis`, returning `1` for trailing axes beyond `ndim`.
pub fn Tensor::dim(self : Tensor, axis : Int32) -> Int32 {
  self.shape.get_or(axis, 1)
}

///|
/// The exact N-dimensional shape.
pub fn Tensor::ne(self : Tensor) -> Array[Int32] {
  self.shape.to_array()
}

///|
/// The shape padded to four dimensions with ones, for legacy 4D kernels.
pub fn Tensor::ne4(self : Tensor) -> Array[Int32] {
  self.shape.to_ne4()
}

///|
/// The N-dimensional strides, in bytes.
pub fn Tensor::nb(self : Tensor) -> Array[Int32] {
  self.strides.to_array()
}

///|
pub fn Tensor::byte_offset(self : Tensor) -> Int32 {
  self.byte_offset
}

///|
pub fn Tensor::set_byte_offset(self : Tensor, offset : Int32) -> Unit {
  self.byte_offset = offset
}

///|
pub fn Tensor::name(self : Tensor) -> String {
  self.name
}

///|
/// Marks this tensor as donated for in-place buffer aliasing.
pub fn Tensor::donate(self : Tensor) -> Tensor {
  self.donated = true
  self
}

///|
pub fn Tensor::set_donated(self : Tensor, donated : Bool) -> Unit {
  self.donated = donated
}

///|
pub fn Tensor::is_donated(self : Tensor) -> Bool {
  self.donated
}

///|
/// Whether `self` and `other` share the same underlying `&Storage` instance.
pub fn Tensor::aliases(self : Tensor, other : Tensor) -> Bool {
  match (self.storage, other.storage) {
    (Some(a), Some(b)) => physical_equal(a, b)
    _ => false
  }
}

///|
/// A copy of the descriptor sharing the same storage and layout with `name`.
pub fn Tensor::with_name(self : Tensor, name~ : String) -> Tensor {
  {
    dtype: self.dtype,
    shape: self.shape,
    strides: self.strides,
    byte_offset: self.byte_offset,
    name,
    donated: self.donated,
    storage: self.storage,
  }
}

///|
/// How many elements the tensor holds.
pub fn Tensor::n_elements(self : Tensor) -> Int32 {
  self.shape.product()
}

///|
/// How many bytes the tensor holds when laid out contiguously (64-bit safe).
pub fn Tensor::byte_len_i64(self : Tensor) -> Int64 {
  self.dtype.storage_bytes(self.n_elements().to_int64())
}

///|
/// How many bytes the tensor holds when laid out contiguously.
pub fn Tensor::byte_len(self : Tensor) -> Int32 {
  let n = self.n_elements()
  let bs = self.dtype.block_size()
  n / bs * self.dtype.block_bytes()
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
  self.byte_offset = 0
}

///|

///|
/// Whether the tensor is one contiguous run of elements/blocks.
pub fn Tensor::is_contiguous(self : Tensor) -> Bool {
  let rank = self.ndim()
  if self.strides.get(0) != self.dtype.block_bytes() {
    return false
  }
  if rank == 1 {
    return true
  }
  let row_bytes = if self.dtype.is_quantized() {
    self.dtype.block_bytes() * (self.shape.get(0) / self.dtype.block_size())
  } else {
    self.dtype.block_bytes() * self.shape.get(0)
  }
  if self.strides.get(1) != row_bytes {
    return false
  }
  for i in 2..<rank {
    if self.strides.get(i) != self.strides.get(i - 1) * self.shape.get(i - 1) {
      return false
    }
  }
  true
}

///|
/// What the tensor answers to in a log: type, shape and name.
pub impl Debug for Tensor with fn to_repr(self) {
  let dims = []
  let ne = self.ne()
  for i, n in ne {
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
  dims_text(self.ne())
}

///|
fn dims_text(ne : Array[Int32]) -> String {
  if ne.is_empty() {
    return ""
  }
  let mut last = 0
  for i, n in ne {
    if n > 1 {
      last = i
    }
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
