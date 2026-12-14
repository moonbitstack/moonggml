// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn to_vec_dtype(dtype : Dtype) -> @moonvec.DType raise Refused {
  match dtype {
    F32 => @moonvec.F32
    F16 => @moonvec.F16
    BF16 => @moonvec.Bf16
    I32 => @moonvec.I32
    _ => raise Refused("\{dtype} cannot bridge to @moonvec.NDArray")
  }
}

///|
fn from_vec_dtype(dtype : @moonvec.DType) -> Dtype raise Refused {
  match dtype {
    @moonvec.F32 => F32
    @moonvec.F16 => F16
    @moonvec.Bf16 => BF16
    @moonvec.I32 => I32
    _ => raise Refused("unsupported @moonvec.DType \{dtype} for Tensor")
  }
}

///|
/// Converts a host tensor into a `@moonvec.NDArray` sharing or copying its bytes.
pub fn Tensor::to_ndarray(self : Tensor) -> @moonvec.NDArray raise Refused {
  let vd = to_vec_dtype(self.dtype)
  let raw = self.bytes()
  @moonvec.from_bytes(raw, self.ne(), dtype=vd) catch {
    err => raise Refused(Show::to_string(err))
  }
}

///|
/// Wraps a `@moonvec.NDArray` as a host `Tensor` (materialising if non-contiguous).
pub fn Tensor::from_ndarray(
  arr : @moonvec.NDArray,
  name~ : String = "",
) -> Tensor raise Refused {
  let dt = from_vec_dtype(arr.dtype())
  let contig = if arr.is_contiguous() {
    arr
  } else {
    arr.copy() catch {
      err => raise Refused(Show::to_string(err))
    }
  }
  let raw = contig.as_bytes_view().to_owned() catch {
      err => raise Refused(Show::to_string(err))
    }
  Tensor::of_bytes(dtype=dt, ne=contig.shape(), bytes=raw, name~)
}
