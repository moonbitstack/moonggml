// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Backward adjoint of `rms_norm`: `(x, grad_out) -> grad_x`.
pub fn Ctx::rms_norm_back(
  self : Ctx,
  x : @tensor.Tensor,
  grad_out : @tensor.Tensor,
  eps~ : Float = 1.0e-5F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "rms_norm_back")
  need_f32(grad_out, "rms_norm_back")
  need_same_shape(x, grad_out, "rms_norm_back")
  self.apply(op=RmsNormBack(eps), src=[x, grad_out], ne=x.ne())
}

///|
/// Backward adjoint of `norm` (layer normalization): `(x, grad_out) -> grad_x`.
pub fn Ctx::layer_norm_back(
  self : Ctx,
  x : @tensor.Tensor,
  grad_out : @tensor.Tensor,
  eps~ : Float = 1.0e-5F,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "layer_norm_back")
  need_f32(grad_out, "layer_norm_back")
  need_same_shape(x, grad_out, "layer_norm_back")
  self.apply(op=LayerNormBack(eps), src=[x, grad_out], ne=x.ne())
}

///|
/// Backward adjoint of `silu`: `(x, grad_out) -> grad_x`.
pub fn Ctx::silu_back(
  self : Ctx,
  x : @tensor.Tensor,
  grad_out : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "silu_back")
  need_f32(grad_out, "silu_back")
  need_same_shape(x, grad_out, "silu_back")
  self.apply(op=SiluBack, src=[x, grad_out], ne=x.ne())
}

///|
/// Backward adjoint of `gelu`: `(x, grad_out) -> grad_x`.
pub fn Ctx::gelu_back(
  self : Ctx,
  x : @tensor.Tensor,
  grad_out : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(x, "gelu_back")
  need_f32(grad_out, "gelu_back")
  need_same_shape(x, grad_out, "gelu_back")
  self.apply(op=GeluBack, src=[x, grad_out], ne=x.ne())
}

///|
/// Backward adjoint of `rope` (inverse rotation): `(grad_out, pos) -> grad_x`.
pub fn Ctx::rope_back(
  self : Ctx,
  grad_out : @tensor.Tensor,
  pos : @tensor.Tensor,
  rope~ : Rope = rope,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(grad_out, "rope_back")
  if pos.dtype() != @tensor.I32 {
    raise @tensor.Refused("rope_back reads positions from I32")
  }
  self.apply(op=RopeBack(rope), src=[grad_out, pos], ne=grad_out.ne())
}

///|
/// Backward adjoint of `soft_max`: `(probs, grad_out) -> grad_logits`.
pub fn Ctx::softmax_back(
  self : Ctx,
  probs : @tensor.Tensor,
  grad_out : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(probs, "softmax_back")
  need_f32(grad_out, "softmax_back")
  need_same_shape(probs, grad_out, "softmax_back")
  self.apply(op=SoftmaxBack, src=[probs, grad_out], ne=probs.ne())
}

///|
/// Backward adjoint of `flash_attn`: `(q, k, v, out, grad_out) -> grad_q`.
pub fn Ctx::flash_attn_back(
  self : Ctx,
  q : @tensor.Tensor,
  k : @tensor.Tensor,
  v : @tensor.Tensor,
  out : @tensor.Tensor,
  grad_out : @tensor.Tensor,
  scale~ : Float,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(q, "flash_attn_back")
  need_f32(k, "flash_attn_back")
  need_f32(v, "flash_attn_back")
  need_f32(out, "flash_attn_back")
  need_f32(grad_out, "flash_attn_back")
  self.apply(op=FlashAttnBack(scale), src=[q, k, v, out, grad_out], ne=q.ne())
}

///|
/// Per-row cross-entropy loss between `logits[vocab, rows]` and I32 `targets[rows]`.
pub fn Ctx::cross_entropy_loss(
  self : Ctx,
  logits : @tensor.Tensor,
  targets : @tensor.Tensor,
) -> @tensor.Tensor raise @tensor.Refused {
  need_f32(logits, "cross_entropy_loss")
  if targets.dtype() != @tensor.I32 {
    raise @tensor.Refused("cross_entropy_loss reads I32 target indices")
  }
  if logits.dim(1) != targets.dim(0) {
    raise @tensor.Refused("cross_entropy_loss row count mismatch")
  }
  self.apply(op=CrossEntropyLoss, src=[logits, targets], ne=[logits.dim(1)])
}
