// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// How a rotation pairs the features of one position.
#derive(Debug, Eq)
pub(all) enum RopeMode {
  ///
  /// The first half of the rotated features turns against the second half.
  Norm
  ///
  /// Neighbouring features turn against each other, which is what most current
  /// models use.
  NeoX
}

///|
/// The rotation a transformer attention applies to keys and queries.
///
/// The defaults are the ones Llama-family models use; `n_dims` of zero means all
/// of the first dimension turns, which is the usual case.
#derive(Debug, Eq)
pub(all) struct Rope {
  ///
  /// How many of the first dimension's features turn. Even; at most `ne0`.
  n_dims : Int32
  mode : RopeMode
  ///
  /// The denominator of the angular step, 10000 in most released models.
  freq_base : Float
  ///
  /// Divides every angle; 1 keeps the trained frequencies.
  freq_scale : Float
  ///
  /// How far the interpolated angles are mixed back towards the extrapolated
  /// ones; 0 is plain interpolation.
  ext_factor : Float
  ///
  /// Multiplies the rotation's magnitude.
  attn_factor : Float
  beta_fast : Float
  beta_slow : Float
  ///
  /// The context the frequency correction was computed for.
  n_ctx_orig : Int32
}

///|
/// The rotation of a model trained at 4096 tokens, unscaled.
pub let rope : Rope = {
  n_dims: 0,
  mode: Norm,
  freq_base: 10000.0F,
  freq_scale: 1.0F,
  ext_factor: 0.0F,
  attn_factor: 1.0F,
  beta_fast: 32.0F,
  beta_slow: 1.0F,
  n_ctx_orig: 4096,
}

///|
/// One step of a graph: an operation, the values it reads, and the value it
/// writes.
///
/// The write side is a fresh tensor, which is what makes the graph a single
/// assignment form: a value is written once, where it is created, and every
/// reader names it.
pub(all) enum Op {
  GetRows
  MulMat
  Add
  Sub
  Mul
  Div
  ///
  /// Multiplies by a constant.
  Scale(Float)
  Relu
  Exp
  Log
  Tanh
  Neg
  Sqrt
  Sum(Int32)
  RmsNorm(Float)
  Norm(Float)
  Rope(Rope)
  ///
  /// A soft maximum over the first dimension, scaled first; a second input, when
  /// there is one, is added as a mask.
  SoftMax(Float)
  Silu
  Gelu
  SwiGlu
  ///
  /// Copies a value into a new one of the same shape.
  Cpy
  ///
  /// Makes a value contiguous.
  Cont
  ///
  /// Reorders the dimensions: result dimension `i` comes from source dimension
  /// `axes[i]`.
  Permute(Array[Int32])
  Transpose
  ///
  /// Reads the same elements under a new shape.
  View(Array[Int32])
  ///
  /// Reads the same elements under a new shape, when the caller means a change
  /// of rank rather than a view.
  Reshape(Array[Int32])
  ArgMax
  FusedTile(@kernel.KernelSpec)
  AllReduce(@mpi.ReduceOp)
}

///|
/// The name an operation goes by in a log and in a refusal.
pub fn Op::name(self : Op) -> String {
  match self {
    GetRows => "get_rows"
    MulMat => "mul_mat"
    Add => "add"
    Sub => "sub"
    Mul => "mul"
    Div => "div"
    Scale(_) => "scale"
    Relu => "relu"
    Exp => "exp"
    Log => "log"
    Tanh => "tanh"
    Neg => "neg"
    Sqrt => "sqrt"
    Sum(_) => "sum"
    RmsNorm(_) => "rms_norm"
    Norm(_) => "norm"
    Rope(_) => "rope"
    SoftMax(_) => "soft_max"
    Silu => "silu"
    Gelu => "gelu"
    SwiGlu => "swiglu"
    Cpy => "cpy"
    Cont => "cont"
    Permute(_) => "permute"
    Transpose => "transpose"
    View(_) => "view"
    Reshape(_) => "reshape"
    ArgMax => "argmax"
    FusedTile(spec) => "fused_tile(\{spec.name})"
    AllReduce(_) => "all_reduce"
  }
}

///|
pub impl Show for Op with fn output(self, logger) {
  logger.write_string(self.name())
}

///|
/// The type a value of the operation has, given the types of its inputs.
pub fn Op::out_dtype(self : Op, src : Array[@tensor.Dtype]) -> @tensor.Dtype {
  match self {
    ArgMax => @tensor.I32
    // The shape & collective operations carry their input's type through;
    // everything else is computed in single precision.
    Cpy | Cont | Permute(_) | Transpose | View(_) | Reshape(_) | AllReduce(_) =>
      src[0]
    _ => @tensor.F32
  }
}
