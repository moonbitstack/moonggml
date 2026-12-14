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
