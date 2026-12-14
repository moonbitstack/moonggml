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
/// Zero-copy strided slice view sharing the underlying storage.
pub fn Tensor::slice_view(
  self : Tensor,
  starts~ : Array[Int32],
  sizes~ : Array[Int32],
  steps? : Array[Int32],
  name~ : String = "",
) -> Tensor raise Refused {
  if self.is_quantized() {
    raise Refused("slice_view does not support quantised tensor \{self.dtype}")
  }
  let rank = self.ndim()
  if starts.length() != rank || sizes.length() != rank {
    raise Refused(
      "slice_view expected \{rank} axes, got starts=\{starts.length()} sizes=\{sizes.length()}",
    )
  }
  let step_arr = match steps {
    Some(s) => {
      if s.length() != rank {
        raise Refused("slice_view steps length \{s.length()} != rank \{rank}")
      }
      s
    }
    None => Array::make(rank, 1)
  }
  let new_strides = Array::make(rank, 0)
  let mut offset = self.byte_offset
  for i in 0..<rank {
    let dim = self.dim(i)
    let st = starts[i]
    let sz = sizes[i]
    let step = step_arr[i]
    if step < 1 {
      raise Refused("slice_view step on axis \{i} must be >= 1, got \{step}")
    }
    if st < 0 || sz < 1 || st + (sz - 1) * step >= dim {
      raise Refused(
        "slice_view out of bounds on axis \{i}: start=\{st}, size=\{sz}, step=\{step}, dim=\{dim}",
      )
    }
    let nb_i = self.strides.get(i)
    offset = offset + st * nb_i
    new_strides[i] = nb_i * step
  }
  {
    dtype: self.dtype,
    shape: Dims::of(sizes),
    strides: Dims::of(new_strides),
    byte_offset: offset,
    name: if name == "" {
      self.name
    } else {
      name
    },
    donated: false,
    storage: self.storage,
  }
}

///|
/// Zero-copy transpose view swapping `axis0` and `axis1`.
pub fn Tensor::transpose_view(
  self : Tensor,
  axis0~ : Int32 = 0,
  axis1~ : Int32 = 1,
  name~ : String = "",
) -> Tensor raise Refused {
  let rank = self.ndim()
  if axis0 < 0 || axis0 >= rank || axis1 < 0 || axis1 >= rank {
    raise Refused(
      "transpose_view axes (\{axis0}, \{axis1}) out of range for rank \{rank}",
    )
  }
  let new_shape = self.ne()
  let new_strides = self.nb()
  let tmp_d = new_shape[axis0]
  new_shape[axis0] = new_shape[axis1]
  new_shape[axis1] = tmp_d
  let tmp_s = new_strides[axis0]
  new_strides[axis0] = new_strides[axis1]
  new_strides[axis1] = tmp_s
  {
    dtype: self.dtype,
    shape: Dims::of(new_shape),
    strides: Dims::of(new_strides),
    byte_offset: self.byte_offset,
    name: if name == "" {
      self.name
    } else {
      name
    },
    donated: false,
    storage: self.storage,
  }
}

///|
/// Zero-copy axis permutation view sharing the underlying storage.
pub fn Tensor::permute_view(
  self : Tensor,
  axes~ : Array[Int32],
  name~ : String = "",
) -> Tensor raise Refused {
  let rank = self.ndim()
  if axes.length() != rank {
    raise Refused("permute_view expected \{rank} axes, got \{axes.length()}")
  }
  let seen = Array::make(rank, false)
  let new_shape = Array::make(rank, 0)
  let new_strides = Array::make(rank, 0)
  for i, axis in axes {
    if axis < 0 || axis >= rank {
      raise Refused("permute_view axis \{axis} out of range for rank \{rank}")
    }
    if seen[axis] {
      raise Refused("permute_view repeated axis \{axis}")
    }
    seen[axis] = true
    new_shape[i] = self.dim(axis)
    new_strides[i] = self.strides.get(axis)
  }
  {
    dtype: self.dtype,
    shape: Dims::of(new_shape),
    strides: Dims::of(new_strides),
    byte_offset: self.byte_offset,
    name: if name == "" {
      self.name
    } else {
      name
    },
    donated: false,
    storage: self.storage,
  }
}

///|
/// Zero-copy reshape view (requires `is_contiguous()`).
pub fn Tensor::reshape_view(
  self : Tensor,
  ne~ : Array[Int32],
  name~ : String = "",
) -> Tensor raise Refused {
  if !self.is_contiguous() {
    raise Refused("reshape_view requires a contiguous tensor")
  }
  let target = Tensor::new(dtype=self.dtype, ne~, name~)
  if target.n_elements() != self.n_elements() {
    raise Refused(
      "reshape_view keeps the count; \{self.shape_text()} holds \{self.n_elements()}, \{dims_text(ne)} holds \{target.n_elements()}",
    )
  }
  {
    dtype: self.dtype,
    shape: target.shape,
    strides: target.strides,
    byte_offset: self.byte_offset,
    name: if name == "" {
      self.name
    } else {
      name
    },
    donated: false,
    storage: self.storage,
  }
}

///|
/// Zero-copy broadcast view (sets stride to `0` along expanded unit axes).
pub fn Tensor::broadcast_view(
  self : Tensor,
  ne~ : Array[Int32],
  name~ : String = "",
) -> Tensor raise Refused {
  if self.is_quantized() {
    raise Refused(
      "broadcast_view does not support quantised tensor \{self.dtype}",
    )
  }
  let target_rank = ne.length()
  if target_rank < self.ndim() {
    raise Refused(
      "broadcast_view target rank \{target_rank} < source rank \{self.ndim()}",
    )
  }
  let new_strides = Array::make(target_rank, 0)
  for i in 0..<target_rank {
    if ne[i] < 1 {
      raise Refused("broadcast_view dimension \{i} is \{ne[i]}")
    }
    if i < self.ndim() {
      let sd = self.dim(i)
      if sd == ne[i] {
        new_strides[i] = self.strides.get(i)
      } else if sd == 1 {
        new_strides[i] = 0
      } else {
        raise Refused(
          "broadcast_view cannot expand axis \{i} from \{sd} to \{ne[i]}",
        )
      }
    } else {
      new_strides[i] = 0
    }
  }
  {
    dtype: self.dtype,
    shape: Dims::of(ne),
    strides: Dims::of(new_strides),
    byte_offset: self.byte_offset,
    name: if name == "" {
      self.name
    } else {
      name
    },
    donated: false,
    storage: self.storage,
  }
}

///|
/// Copies any strided/offset host view into a fresh contiguous host tensor.
pub fn Tensor::materialize(
  self : Tensor,
  name~ : String = "",
) -> Tensor raise Refused {
  let out_name = if name == "" { self.name } else { name }
  let out = Tensor::new(dtype=self.dtype, ne=self.ne(), name=out_name)
  let src_img = self.image()
  let dst_img = FixedArray::make(out.byte_len(), b'\x00')
  if self.is_contiguous() {
    for i in 0..<out.byte_len() {
      dst_img[i] = src_img[self.byte_offset + i]
    }
  } else {
    if self.is_quantized() {
      raise Refused(
        "materialize cannot unpack non-contiguous quantised tensor \{self.dtype}",
      )
    }
    let elem_bytes = self.dtype.block_bytes()
    let total = self.n_elements()
    let rank = self.ndim()
    for flat in 0..<total {
      let src_byte = self.strided_byte_offset(flat)
      let dst_byte = flat * elem_bytes
      for b in 0..<elem_bytes {
        dst_img[dst_byte + b] = src_img[src_byte + b]
      }
    }
    ignore(rank)
  }
  out.set_storage(HostStorage::of_image(image=dst_img))
  out
}

///|
fn Tensor::strided_byte_offset(self : Tensor, flat : Int32) -> Int32 {
  let rank = self.ndim()
  let mut rem = flat
  let mut off = self.byte_offset
  for k in 0..<rank {
    let ext = self.shape.get(k)
    let coord = rem % ext
    rem = rem / ext
    off = off + coord * self.strides.get(k)
  }
  off
}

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
    F16 => read_f16(image, byte_at)
    BF16 => bf16_to_f32(read_u16_le(image, byte_at))
    I32 => raise Refused("\{self.dtype} is not a float type")
    _ => raise Refused("\{self.dtype} is quantised; dequantise the row first")
  }
}

///|
/// The numbers as floats, in logical row-major order (honouring views and offsets).
pub fn Tensor::to_f32(self : Tensor) -> Array[Float] raise Refused {
  let n = self.n_elements()
  let image = self.image()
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
        out[i] = read_f16(image, byte_at)
      }
    BF16 =>
      for i in 0..<n {
        let byte_at = if contig {
          self.byte_offset + i * 2
        } else {
          self.strided_byte_offset(i)
        }
        out[i] = bf16_to_f32(read_u16_le(image, byte_at))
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
