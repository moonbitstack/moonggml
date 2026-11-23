// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// One buffer the plan asks for: the value it holds, how many bytes it needs,
/// and the steps between which it has to stay alive.
///
/// `last` is the step that reads the value for the last time; a value nobody
/// reads, or one the caller keeps, lives to the end of the graph.
pub(all) struct Slot {
  tensor : @tensor.Tensor
  bytes : Int32
  first : Int32
  last : Int32
}

///|
/// Every buffer a graph needs, and how much memory they take at the busiest
/// moment.
///
/// The slots are in step order, one per value the graph produces.
pub struct Plan {
  slots : Array[Slot]
  peak_bytes : Int32
}

///|
pub fn Plan::new(slots~ : Array[Slot]) -> Plan {
  // The busiest moment is where the summed size of the live slots is largest.
  let mut peak = 0
  for i in 0..<slots.length() {
    let mut live = 0
    for slot in slots {
      if slot.first <= i && i <= slot.last {
        live = live + slot.bytes
      }
    }
    if live > peak {
      peak = live
    }
  }
  { slots, peak_bytes: peak, }
}

///|
/// The buffers, in step order.
pub fn Plan::slots(self : Plan) -> Array[Slot] {
  self.slots.copy()
}

///|
/// How many bytes are alive at the busiest moment.
pub fn Plan::peak_bytes(self : Plan) -> Int32 {
  self.peak_bytes
}

///|
/// The whole of the plan as one line: buffers, bytes, peak.
pub impl Show for Plan with fn output(self, logger) {
  logger.write_string(
    "\{self.slots.length()} buffers, \{self.peak_bytes} bytes at peak",
  )
}
