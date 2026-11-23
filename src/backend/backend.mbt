// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A range of steps one backend runs: from `first` up to, not including, `last`.
///
/// A slice names the backend that runs it, so a caller can print the schedule
/// without holding the schedule's own list of backends.
pub struct Slice {
  backend : &Backend
  first : Int32
  last : Int32
}

///|
pub fn Slice::new(backend~ : &Backend, first~ : Int32, last~ : Int32) -> Slice {
  { backend, first, last, }
}

///|
pub fn Slice::backend(self : Slice) -> &Backend {
  self.backend
}

///|
pub fn Slice::first(self : Slice) -> Int32 {
  self.first
}

///|
/// One past the last step of the slice.
pub fn Slice::last(self : Slice) -> Int32 {
  self.last
}

///|
/// How many steps the slice holds.
pub fn Slice::len(self : Slice) -> Int32 {
  self.last - self.first
}

///|
/// Whether the slice holds the step at `index`.
pub fn Slice::contains(self : Slice, index : Int32) -> Bool {
  index >= self.first && index < self.last
}

///|
/// A place the graph can run.
///
/// A backend owns memory, moves bytes in and out of it, and runs a range of
/// steps. Which steps it can run is its own business: the schedule asks, and
/// splits the graph where the answer changes.
pub(open) trait Backend {
  fn name(Self) -> String

  ///|
  /// Whether this backend can run the operation at all. A shape or a type it
  /// cannot take is refused when the step runs, not here.
  fn supports_op(Self, op : @graph.Op) -> Bool

  ///|
  /// Gives the value a place to live, big enough for its bytes.
  fn alloc(Self, tensor : @tensor.Tensor) -> Unit raise @tensor.Refused

  ///|
  /// Writes `bytes` into the value's storage.
  fn upload(Self, tensor : @tensor.Tensor, bytes : Bytes) -> Unit raise @tensor.Refused

  ///|
  /// A copy of the value's bytes.
  fn read_back(Self, tensor : @tensor.Tensor) -> Bytes raise @tensor.Refused

  ///|
  /// Runs the steps of `slice`, in order, reading and writing the storage the
  /// values already have.
  fn compute(Self, graph : @graph.Graph, slice : Slice) -> Unit raise @tensor.Refused
}
