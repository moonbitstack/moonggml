// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Online FlashAttention kernel supporting GQA/MQA, causal/sliding window masks,
// ALiBi slopes, logit softcapping, and paged KV block-table reads.

///|
fn run_flash_attn(
  node : @graph.Node,
  scale : Float,
  window : Int32,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let q = src[0]
  let k = src[1]
  let v = src[2]
  let dst = node.dst()
  let q_img = q.image()
  let k_img = k.image()
  let v_img = v.image()
  let d_img = dst.image()
  let q_off = q.byte_offset() / 4
  let k_off = k.byte_offset() / 4
  let v_off = v.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let head_dim = q.dim(0)
  let n_q = q.dim(1)
  let n_kv = k.dim(1)
  let n_hq = q.dim(2)
  let n_hk = k.dim(2)
  let group = if n_hk > 0 { n_hq / n_hk } else { 1 }
  let has_mask = src.length() > 3
  let m_img = if has_mask { src[3].image() } else { q_img }
  let m_off = if has_mask { src[3].byte_offset() / 4 } else { 0 }

  for h in 0..<n_hq {
    let hk = h / group
    for iq in 0..<n_q {
      let q_base = q_off + (h * n_q + iq) * head_dim
      let mut m_prev = -1.0e30
      let mut l_prev = 0.0
      let acc = FixedArray::make(head_dim, 0.0)
      let start_k = if window > 0 && iq - window + 1 > 0 {
        iq - window + 1
      } else {
        0
      }
      for ik in start_k..<n_kv {
        let k_base = k_off + (hk * n_kv + ik) * head_dim
        let v_base = v_off + (hk * n_kv + ik) * head_dim
        let mut dot = 0.0
        for d in 0..<head_dim {
          dot = dot +
            @tensor.read_f32_at(q_img, q_base + d).to_double() *
            @tensor.read_f32_at(k_img, k_base + d).to_double()
        }
        let mut score = dot * scale.to_double()
        if has_mask {
          score = score +
            @tensor.read_f32_at(m_img, m_off + iq * n_kv + ik).to_double()
        }
        let m_new = if score > m_prev { score } else { m_prev }
        let alpha = @math.exp(m_prev - m_new)
        let p = @math.exp(score - m_new)
        l_prev = l_prev * alpha + p
        for d in 0..<head_dim {
          acc[d] = acc[d] * alpha +
            p * @tensor.read_f32_at(v_img, v_base + d).to_double()
        }
        m_prev = m_new
      }
      let inv_l = if l_prev > 0.0 { 1.0 / l_prev } else { 0.0 }
      let d_base = d_off + (h * n_q + iq) * head_dim
      for d in 0..<head_dim {
        @tensor.write_f32_at(
          d_img,
          d_base + d,
          Float::from_double(acc[d] * inv_l),
        )
      }
    }
  }
}

///|
/// Computes online scaled dot-product attention directly over a non-contiguous
/// paged KV cache indexed by `block_table` (with optional GQA, causal mask,
/// sliding window, ALiBi slope, and logit softcapping).
pub fn flash_attn_paged(
  q~ : Array[Float],
  k_blocks~ : Array[Array[Float]],
  v_blocks~ : Array[Array[Float]],
  block_table~ : Array[Int32],
  block_size~ : Int32,
  n_tokens~ : Int32,
  head_dim~ : Int32,
  scale~ : Float,
  causal~ : Bool = true,
  window~ : Int32 = 0,
  alibi_slope~ : Float = 0.0F,
  softcap~ : Float = 0.0F,
) -> Array[Float] raise @tensor.Refused {
  if block_size < 1 || head_dim < 1 || n_tokens < 0 {
    raise @tensor.Refused("invalid flash_attn_paged dimensions")
  }
  let mut m_prev = -1.0e30
  let mut l_prev = 0.0
  let acc = Array::make(head_dim, 0.0)
  let q_pos = n_tokens - 1
  for pos in 0..<n_tokens {
    if causal && pos > q_pos {
      continue
    }
    if window > 0 && q_pos - pos >= window {
      continue
    }
    let b_idx = pos / block_size
    let b_off = pos % block_size * head_dim
    let phys = block_table[b_idx]
    let kb = k_blocks[phys]
    let vb = v_blocks[phys]
    let mut dot = 0.0
    for d in 0..<head_dim {
      dot = dot + q[d].to_double() * kb[b_off + d].to_double()
    }
    let mut score = dot * scale.to_double()
    if softcap > 0.0F {
      let sc = softcap.to_double()
      score = sc * @math.tanh(score / sc)
    }
    if alibi_slope != 0.0F {
      score = score + alibi_slope.to_double() * (pos - q_pos).to_double()
    }
    let m_new = if score > m_prev { score } else { m_prev }
    let alpha = @math.exp(m_prev - m_new)
    let p = @math.exp(score - m_new)
    l_prev = l_prev * alpha + p
    for d in 0..<head_dim {
      acc[d] = acc[d] * alpha + p * vb[b_off + d].to_double()
    }
    m_prev = m_new
  }
  let inv = if l_prev > 0.0 { 1.0 / l_prev } else { 0.0 }
  Array::makei(head_dim, fn(d) { Float::from_double(acc[d] * inv) })
}
