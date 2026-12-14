---
name: moonggml
description: "Tensors and computation graphs for MoonBit: build a graph of transformer operations, run it on a CPU backend, and read or write quantised weights. Use when a task needs matrix products over weights in blocks, RMS or layer normalisation, rotary embeddings, softmax with a mask, SiLU, GELU or SwiGLU, gather, or a plan of where intermediates live."
---

# moonggml

`moonggml` builds a graph of tensor operations and runs it on a backend. Every
operation returns a new tensor; nothing is rewritten in place. Shapes and types
are checked while the graph is built, so a mistake is reported where it is made.

```bash
moon add moonbitstack/moonggml
```

```mbt nocheck
import {
  "moonbitstack/moonggml/tensor",
  "moonbitstack/moonggml/graph",
  "moonbitstack/moonggml/backend",
  "moonbitstack/moonggml/cpu",
  "moonbitstack/moonggml/sched",
}
```

The first dimension is the fastest one, so a tensor of shape `[k, n]` holds `n`
rows of `k` numbers each.

## Build a graph and run it

```mbt
let ctx = @graph.Ctx::new()
let weights = @tensor.Tensor::from_f32(ne = [4, 8], data = Array::make(32, 0.5))
let input = @tensor.Tensor::from_f32(ne = [4, 3], data = Array::make(12, 1.0))
let projected = ctx.mul_mat(ctx.input(weights), ctx.input(input))
let activated = ctx.silu(ctx.rms_norm(projected))
let _ = ctx.output(activated)

let backend : &@backend.Backend = @cpu.cpu
let sched = @sched.Sched::fresh(backends = [backend])
sched.compute(graph = ctx.graph())

assert_eq(activated.ne(), [8, 3])
```

`Sched::compute` reserves memory from the plan and then runs the graph, so an
explicit `reserve` is only needed to read the plan first.

## Weights in blocks

A quantised tensor is bytes in the format's layout. Write one with `quantize_into`
(Q8_0 and Q4_0 have a writer), read any of them with `dequantize_row`:

```mbt
let values : Array[Float] = Array::make(32, 0.25)
let blocks = FixedArray::make(@tensor.Q8_0.row_bytes(32), b'\x00')
@quant.quantize_into(dtype = @tensor.Q8_0, values = values[:], image = blocks)
let weight = @tensor.Tensor::of_image(dtype = @tensor.Q8_0, ne = [32, 1], image = blocks)
assert_eq(weight.byte_len(), 34)
```

`mul_mat` and `get_rows` read such a weight directly: they unpack a row into
single precision and compute with it.

## Attention pieces

```mbt
let ctx3 = @graph.Ctx::new()
// Two heads of eight features over three tokens, and the positions they sit at.
let q = @tensor.Tensor::from_f32(ne = [8, 2, 3], data = Array::make(48, 0.1))
let pos = @tensor.Tensor::from_i32(ne = [3], data = [0, 1, 2])
let turned = ctx3.rope(ctx3.input(q), ctx3.input(pos))
// Every head against every head, then a soft maximum over the heads.
let scores = ctx3.mul_mat(turned, turned)
let attended = ctx3.soft_max(scores, scale = 0.35355338)
assert_eq(attended.ne(), [2, 2, 3])
```

## Things that catch people

- `mul_mat(a, b)` multiplies `a[k, m]` by `b[k, n]` and gives `[m, n]`: the inner
  length is the first dimension of both, and the weight comes first.
- `add` and `mul` need exactly one shape; there is no broadcasting. `soft_max`
  broadcasts a mask across rows only when the shapes match exactly.
- A quantised tensor's first dimension must fill whole blocks (32 for the older
  formats, 256 for the K-quants). `Tensor::new` refuses anything else instead of
  padding.
- `argmax` answers I32, one number per row of a matrix, and picks the last of
  several equal maxima.
- `view`, `reshape`, `permute` and `transpose` graph ops produce a contiguous
  tensor whose elements are in the new order; for zero-copy strided views
  without copying bytes, use `Tensor::slice_view`, `transpose_view`,
  `permute_view`, `reshape_view`, and `broadcast_view`.
- Use `@plan.RewritePass` (backed by `moonstl/egraph` + `moonsmt`) and
  `@plan.FusePass` (lowering to `moontile`) with `@sched.Sched::arena` for
  static lifetime buffer reuse and `Donate` in-place aliasing.
- A value that is not in `ctx.input` has no numbers until the graph runs;
  reading it before that is refused.
