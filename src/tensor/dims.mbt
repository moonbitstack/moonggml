// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Compact N-dimensional vector: up to 6 axes stored inline with zero heap
/// allocation, spilling to `extra` only when `rank > 6`.
#derive(Eq, @debug.Debug)
pub struct Dims {
  rank : Int32
  d0 : Int32
  d1 : Int32
  d2 : Int32
  d3 : Int32
  d4 : Int32
  d5 : Int32
  extra : Array[Int32]?
}

///|
pub fn Dims::of(values : Array[Int32]) -> Dims {
  let rank = values.length()
  let d0 = if rank > 0 { values[0] } else { 1 }
  let d1 = if rank > 1 { values[1] } else { 1 }
  let d2 = if rank > 2 { values[2] } else { 1 }
  let d3 = if rank > 3 { values[3] } else { 1 }
  let d4 = if rank > 4 { values[4] } else { 1 }
  let d5 = if rank > 5 { values[5] } else { 1 }
  let extra = if rank > 6 {
    let tail = Array::make(rank - 6, 0)
    for i in 6..<rank {
      tail[i - 6] = values[i]
    }
    Some(tail)
  } else {
    None
  }
  { rank, d0, d1, d2, d3, d4, d5, extra, }
}

///|
pub fn Dims::rank(self : Dims) -> Int32 {
  self.rank
}

///|
#alias("_[_]")
pub fn Dims::get(self : Dims, axis : Int32) -> Int32 {
  self.get_or(axis, 1)
}

///|
pub fn Dims::get_or(self : Dims, axis : Int32, default_val : Int32) -> Int32 {
  if axis < 0 || axis >= self.rank {
    return default_val
  }
  match axis {
    0 => self.d0
    1 => self.d1
    2 => self.d2
    3 => self.d3
    4 => self.d4
    5 => self.d5
    _ =>
      match self.extra {
        Some(tail) => tail[axis - 6]
        None => default_val
      }
  }
}

///|
pub fn Dims::to_array(self : Dims) -> Array[Int32] {
  let out = Array::make(self.rank, 0)
  for i in 0..<self.rank {
    out[i] = self.get(i)
  }
  out
}

///|
pub fn Dims::to_ne4(self : Dims) -> Array[Int32] {
  [self.get(0), self.get(1), self.get(2), self.get(3)]
}

///|
pub fn Dims::product(self : Dims) -> Int32 {
  let mut acc = 1
  for i in 0..<self.rank {
    acc = acc * self.get(i)
  }
  acc
}
