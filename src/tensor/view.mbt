// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
