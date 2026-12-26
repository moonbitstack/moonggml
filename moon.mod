name = "moonbitstack/moonggml"

version = "0.1.7"

readme = "README.md"

repository = "https://github.com/moonbitstack/moonggml"

license = "Apache-2.0"

keywords = [
  "tensor",
  "tensors",
  "computation-graph",
  "dataflow",
  "ggml",
  "gguf",
  "inference",
  "machine-learning",
  "deep-learning",
  "neural-network",
  "transformer",
  "attention",
  "quantization",
  "quantized-weights",
  "k-quants",
  "q4-0",
  "q8-0",
  "dequantization",
  "matmul",
  "matrix-multiplication",
  "rms-norm",
  "layer-norm",
  "rotary-embedding",
  "rope",
  "softmax",
  "silu",
  "gelu",
  "swiglu",
  "argmax",
  "gather",
  "webgpu",
  "gpu",
  "simd",
  "cpu",
  "backend",
  "scheduler",
  "memory-planning",
  "llm",
  "ai",
  "graph",
]

description = "Unified training and inference tensor runtime: N-D strided views, GGUF block quantisation, algebraic rewrite and tiled fusion passes, static arena planner, device mesh sharding, and CPU/WebGPU backends for MoonBit."

source = "src"

import {
  "moonbitlang/async@0.22.11",
  "moonbitstack/moonnum@0.6.1",
  "moonbitstack/moongguf@0.1.9",
  "moonbitstack/moonstl@0.7.2",
  "moonbitstack/moonvar@0.5.0",
  "moonbitstack/moonvec@0.2.7",
  "moonbitstack/moonsmt@0.1.7",
  "moonbitstack/moondask@0.1.8",
  "moonbitstack/moontile@0.1.7",
  "moonbitstack/moonwgpu@0.3.2",
}
