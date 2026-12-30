// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-Head Latent Attention (MLA) absorbed-projection kernel (DeepSeek-V2/V3).
// Operates directly on the compressed KV latent cache `c_kv[d_c, n_tok]` and
// decoupled RoPE key cache `k_rope[d_r, n_tok]` without expanding full K/V heads.

///|
/// Computes absorbed MLA attention output directly over compressed latent
/// vectors `c_kv` and decoupled RoPE keys `k_rope` using online softmax.
pub fn mla_attn_direct(
  q_nope~ : Array[Float],
  q_rope~ : Array[Float],
  c_kv~ : Array[Float],
  k_rope~ : Array[Float],
  d_c~ : Int32,
  d_r~ : Int32,
  n_heads~ : Int32,
  n_tokens~ : Int32,
  scale~ : Float,
) -> Array[Float] raise @tensor.Refused {
  if d_c < 1 || d_r < 0 || n_heads < 1 || n_tokens < 1 {
    raise @tensor.Refused("invalid mla_attn_direct dimensions")
  }
  let out = Array::make(d_c * n_heads, 0.0F)
  for h in 0..<n_heads {
    let qn_base = h * d_c
    let qr_base = h * d_r
    let mut m_prev = -1.0e30
    let mut l_prev = 0.0
    let acc = Array::make(d_c, 0.0)
    for t in 0..<n_tokens {
      let c_base = t * d_c
      let kr_base = t * d_r
      let mut dot = 0.0
      for i in 0..<d_c {
        dot = dot +
          q_nope[qn_base + i].to_double() * c_kv[c_base + i].to_double()
      }
      for i in 0..<d_r {
        dot = dot +
          q_rope[qr_base + i].to_double() * k_rope[kr_base + i].to_double()
      }
      let score = dot * scale.to_double()
      let m_new = if score > m_prev { score } else { m_prev }
      let alpha = @math.exp(m_prev - m_new)
      let p = @math.exp(score - m_new)
      l_prev = l_prev * alpha + p
      for i in 0..<d_c {
        acc[i] = acc[i] * alpha + p * c_kv[c_base + i].to_double()
      }
      m_prev = m_new
    }
    let inv = if l_prev > 0.0 { 1.0 / l_prev } else { 0.0 }
    for i in 0..<d_c {
      out[qn_base + i] = Float::from_double(acc[i] * inv)
    }
  }
  out
}

///|
fn run_mla_attn(
  node : @graph.Node,
  scale : Float,
  d_c : Int32,
  d_r : Int32,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let q_nope = src[0].to_f32()
  let q_rope = src[1].to_f32()
  let c_kv = src[2].to_f32()
  let k_rope = src[3].to_f32()
  let n_heads = src[0].dim(1)
  let n_tokens = src[2].dim(1)
  let out = mla_attn_direct(
    q_nope~,
    q_rope~,
    c_kv~,
    k_rope~,
    d_c~,
    d_r~,
    n_heads~,
    n_tokens~,
    scale~,
  )
  let d = node.dst().image()
  let d_off = node.dst().byte_offset() / 4
  for i, v in out {
    @tensor.write_f32_at(d, d_off + i, v)
  }
}
