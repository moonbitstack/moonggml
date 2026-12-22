// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Copies the rows of a table that the row numbers name, in the order they name
/// them. A row may be named twice, and a quantised row is unpacked on the way
/// out.
fn run_get_rows(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let table = src[0]
  let ids = src[1]
  let dst = node.dst()
  let row = table.dim(0)
  let rows = table.dim(1)
  let table_image = table.image()
  let id_image = ids.image()
  let d = dst.image()
  let t_off = table.byte_offset()
  let t_elem_off = t_off / 4
  let id_off = ids.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let row_bytes = table.dtype().row_bytes(row)
  let count = ids.n_elements()
  for k in 0..<count {
    let id = @tensor.read_i32_at(id_image, id_off + k)
    if id < 0 || id >= rows {
      raise @tensor.Refused("row \{id} of a table with \{rows} rows is not one")
    }
    if table.is_quantized() {
      @quant.dequantize_into_image(
        dtype=table.dtype(),
        image=table_image,
        offset=t_off + id * row_bytes,
        dst=d,
        dst_index=d_off + k * row,
        n=row,
      )
    } else {
      for i in 0..<row {
        @tensor.write_f32_at(
          d,
          d_off + k * row + i,
          @tensor.read_f32_at(table_image, t_elem_off + id * row + i),
        )
      }
    }
  }
}

///|
/// Writes `src_rows` into a copy of `table` at the rows specified by `ids`.
fn run_set_rows(node : @graph.Node) -> Unit raise @tensor.Refused {
  let src = node.src()
  let table = src[0]
  let rows = src[1]
  let ids = src[2]
  let dst = node.dst()
  let t_img = table.image()
  let r_img = rows.image()
  let id_img = ids.image()
  let d_img = dst.image()
  let t_off = table.byte_offset() / 4
  let r_off = rows.byte_offset() / 4
  let id_off = ids.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let n_total = dst.n_elements()
  for i in 0..<n_total {
    @tensor.write_f32_at(
      d_img,
      d_off + i,
      @tensor.read_f32_at(t_img, t_off + i),
    )
  }
  let width = table.dim(0)
  let n_rows = table.dim(1)
  let count = ids.n_elements()
  for k in 0..<count {
    let id = @tensor.read_i32_at(id_img, id_off + k)
    if id < 0 || id >= n_rows {
      raise @tensor.Refused("set_rows id \{id} out of range 0..<\{n_rows}")
    }
    for i in 0..<width {
      @tensor.write_f32_at(
        d_img,
        d_off + id * width + i,
        @tensor.read_f32_at(r_img, r_off + k * width + i),
      )
    }
  }
}

///|
/// Sparse routed MoE matrix multiplication:
/// `experts[k, m, n_exp] * x[k, n_slot, n_tok]` indexed by `ids[n_slot, n_tok]`.
fn run_mul_mat_id(
  node : @graph.Node,
  vector : Bool,
) -> Unit raise @tensor.Refused {
  let src = node.src()
  let experts = src[0]
  let x = src[1]
  let ids = src[2]
  let dst = node.dst()
  let k = experts.dim(0)
  let m = experts.dim(1)
  let n_exp = experts.dim(2)
  let n_slot = ids.dim(0)
  let n_tok = ids.dim(1)
  let exp_img = experts.image()
  let x_img = x.image()
  let id_img = ids.image()
  let d_img = dst.image()
  let exp_off = experts.byte_offset()
  let x_off = x.byte_offset()
  let id_off = ids.byte_offset() / 4
  let d_off = dst.byte_offset() / 4
  let row_bytes = experts.dtype().row_bytes(k)
  let exp_stride = row_bytes * m
  let is_quant = experts.dtype() != @tensor.F32
  for t in 0..<n_tok {
    for s in 0..<n_slot {
      let eid = @tensor.read_i32_at(id_img, id_off + t * n_slot + s)
      if eid < 0 || eid >= n_exp {
        raise @tensor.Refused("mul_mat_id expert id \{eid} out of 0..<\{n_exp}")
      }
      let x_slot = if x.dim(1) == 1 { 0 } else { s }
      let xb = x_off + (t * x.dim(1) + x_slot) * k * 4
      let eb = exp_off + eid * exp_stride
      for row in 0..<m {
        let sum = if is_quant {
          @quant.vec_dot_f32_q(
            dtype=experts.dtype(),
            exp_img,
            eb + row * row_bytes,
            x_img,
            xb,
            k,
          )
        } else {
          dot_f32(exp_img, eb + row * k * 4, x_img, xb, k, vector)
        }
        @tensor.write_f32_at(d_img, d_off + (t * n_slot + s) * m + row, sum)
      }
    }
  }
}
