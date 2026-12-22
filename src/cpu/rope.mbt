// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Turns each head at a position by the angles that position has.
///
/// The angle of the k-th pair is `pos * base^(-2k / n_dims)`, scaled and, when
/// the model was stretched beyond its trained context, bent back towards the
/// extrapolated angle for the first few pairs — the correction a model needs to
/// keep working past the length it was trained on.
fn run_rope(
  node : @graph.Node,
  cfg : @graph.Rope,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let a = src[0].image()
  let positions = src[1].image()
  let dst = node.dst()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let p_off = src[1].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n_embd = dst.dim(0)
  let n_head = dst.dim(1)
  let n_tok = dst.dim(2)
  let batch = dst.dim(3)
  let n_dims = cfg.n_dims
  let half = n_dims / 2
  let theta_scale = @math.powf(cfg.freq_base, -2.0F / Float::from_int(n_dims))
  let (low, high) = if cfg.ext_factor != 0.0F {
    correction_dims(cfg)
  } else {
    (0.0F, 0.0F)
  }
  for i3 in 0..<batch {
    for i2 in 0..<n_tok {
      let pos = Float::from_int(@tensor.read_i32_at(positions, p_off + i2))
      for i1 in 0..<n_head {
        let base = ((i3 * n_tok + i2) * n_head + i1) * n_embd
        for i in n_dims..<n_embd {
          @tensor.write_f32_at(
            d,
            d_off + base + i,
            @tensor.read_f32_at(a, a_off + base + i),
          )
        }
        let mut theta = pos
        for k in 0..<half {
          let (cos_theta, sin_theta) = yarn(theta, cfg, low, high, k * 2)
          let x0_at = match cfg.mode {
            @graph.Norm => k * 2
            @graph.NeoX => k
          }
          let x1_at = match cfg.mode {
            @graph.Norm => k * 2 + 1
            @graph.NeoX => k + half
          }
          let x0 = @tensor.read_f32_at(a, a_off + base + x0_at)
          let x1 = @tensor.read_f32_at(a, a_off + base + x1_at)
          @tensor.write_f32_at(
            d,
            d_off + base + x0_at,
            x0 * cos_theta - x1 * sin_theta,
          )
          @tensor.write_f32_at(
            d,
            d_off + base + x1_at,
            x0 * sin_theta + x1 * cos_theta,
          )
          theta = theta * theta_scale
        }
      }
    }
  }
}

///|
/// The cosine and sine of one pair's angle.
fn yarn(
  theta_extrap : Float,
  cfg : @graph.Rope,
  low : Float,
  high : Float,
  i0 : Int32,
) -> (Float, Float) {
  let theta_interp = cfg.freq_scale * theta_extrap
  let mut theta = theta_interp
  let mut magnitude = cfg.attn_factor
  if cfg.ext_factor != 0.0F {
    let ramp = yarn_ramp(low, high, i0) * cfg.ext_factor
    theta = theta_interp * (1.0F - ramp) + theta_extrap * ramp
    magnitude = magnitude * (1.0F + 0.1F * @math.lnf(1.0F / cfg.freq_scale))
  }
  (@math.cosf(theta) * magnitude, @math.sinf(theta) * magnitude)
}

///|
/// How much of the extrapolated angle a pair keeps: none at the low end of the
/// correction, all of it at the high end.
fn yarn_ramp(low : Float, high : Float, i0 : Int32) -> Float {
  let span = if high - low < 0.001F { 0.001F } else { high - low }
  let y = (Float::from_int(i0 / 2) - low) / span
  let clamped = if y < 0.0F { 0.0F } else if y > 1.0F { 1.0F } else { y }
  1.0F - clamped
}

///|
/// The range of pairs whose angles are interpolated rather than extrapolated.
///
/// The ends are widened to whole pairs, which is what the reference does: a
/// correction that stops in the middle of a pair would bend one feature more
/// than its partner.
fn correction_dims(cfg : @graph.Rope) -> (Float, Float) {
  let start = correction_dim(cfg, cfg.beta_fast).floor()
  let end = correction_dim(cfg, cfg.beta_slow).ceil()
  let low = if start < 0.0F { 0.0F } else { start }
  let high = if end > Float::from_int(cfg.n_dims - 1) {
    Float::from_int(cfg.n_dims - 1)
  } else {
    end
  }
  (low, high)
}

///|
fn correction_dim(cfg : @graph.Rope, turns : Float) -> Float {
  let ctx = Float::from_int(cfg.n_ctx_orig)
  let inside = ctx / (turns * 2.0F * 3.14159265358979323846F)
  Float::from_int(cfg.n_dims) *
  @math.lnf(inside) /
  (2.0F * @math.lnf(cfg.freq_base))
}

///|
/// 2D rotary position embedding for vision tokens: rotates the first half of
/// `n_dims` by `pos_h` and the second half by `pos_w`, reading `(pos_h, pos_w)`
/// pairs from `positions`.
fn run_rope_2d(
  node : @graph.Node,
  cfg : @graph.Rope,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let a = src[0].image()
  let positions = src[1].image()
  let dst = node.dst()
  let d = dst.image()
  let a_off = src[0].byte_offset() / 4
  let p_off = src[1].byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n_embd = dst.dim(0)
  let n_head = dst.dim(1)
  let n_tok = dst.dim(2)
  let batch = dst.dim(3)
  let n_dims = if cfg.n_dims == 0 { n_embd } else { cfg.n_dims }
  let half_dim = n_dims / 2
  let qtr = half_dim / 2
  let theta_scale = @math.powf(cfg.freq_base, -2.0F / Float::from_int(half_dim))
  for i3 in 0..<batch {
    for i2 in 0..<n_tok {
      let pos_h = Float::from_int(
        @tensor.read_i32_at(positions, p_off + i2 * 2),
      )
      let pos_w = Float::from_int(
        @tensor.read_i32_at(positions, p_off + i2 * 2 + 1),
      )
      for i1 in 0..<n_head {
        let base = ((i3 * n_tok + i2) * n_head + i1) * n_embd
        for i in n_dims..<n_embd {
          @tensor.write_f32_at(
            d,
            d_off + base + i,
            @tensor.read_f32_at(a, a_off + base + i),
          )
        }
        let mut theta_h = pos_h * cfg.freq_scale
        let mut theta_w = pos_w * cfg.freq_scale
        for k in 0..<qtr {
          let ch = @math.cosf(theta_h) * cfg.attn_factor
          let sh = @math.sinf(theta_h) * cfg.attn_factor
          let x0 = @tensor.read_f32_at(a, a_off + base + k * 2)
          let x1 = @tensor.read_f32_at(a, a_off + base + k * 2 + 1)
          @tensor.write_f32_at(d, d_off + base + k * 2, x0 * ch - x1 * sh)
          @tensor.write_f32_at(d, d_off + base + k * 2 + 1, x0 * sh + x1 * ch)
          let cw = @math.cosf(theta_w) * cfg.attn_factor
          let sw = @math.sinf(theta_w) * cfg.attn_factor
          let w_base = base + half_dim
          let y0 = @tensor.read_f32_at(a, a_off + w_base + k * 2)
          let y1 = @tensor.read_f32_at(a, a_off + w_base + k * 2 + 1)
          @tensor.write_f32_at(d, d_off + w_base + k * 2, y0 * cw - y1 * sw)
          @tensor.write_f32_at(d, d_off + w_base + k * 2 + 1, y0 * sw + y1 * cw)
          theta_h = theta_h * theta_scale
          theta_w = theta_w * theta_scale
        }
      }
    }
  }
}
