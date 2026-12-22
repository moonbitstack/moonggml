// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// One buffer the plan asks for: the value it holds, how many bytes it needs,
/// the steps between which it has to stay alive, its byte offset in an arena
/// (0 when fresh), and an optional donated source tensor it aliases in place.
pub(all) struct Slot {
  tensor : @tensor.Tensor
  bytes : Int32
  first : Int32
  last : Int32
  offset : Int32
  aliased_from : @tensor.Tensor?
}

///|
pub fn Slot::new(
  tensor~ : @tensor.Tensor,
  bytes~ : Int32,
  first~ : Int32,
  last~ : Int32,
  offset~ : Int32 = 0,
  aliased_from? : @tensor.Tensor,
) -> Slot {
  { tensor, bytes, first, last, offset, aliased_from, }
}

///|
/// Every buffer a graph needs, and how much memory they take at the busiest
/// moment.
pub struct Plan {
  slots : Array[Slot]
  peak_bytes : Int32
  arena_bytes : Int32
  uses_arena : Bool
}

///|
fn compute_peak(slots : Array[Slot]) -> Int32 {
  let mut peak = 0
  for i in 0..<slots.length() {
    let mut live = 0
    for slot in slots {
      if slot.aliased_from is None && slot.first <= i && i <= slot.last {
        live = live + slot.bytes
      }
    }
    if live > peak {
      peak = live
    }
  }
  peak
}

///|
pub fn Plan::new(slots~ : Array[Slot]) -> Plan {
  let peak = compute_peak(slots)
  { slots, peak_bytes: peak, arena_bytes: peak, uses_arena: false, }
}

///|
/// A plan backed by a single contiguous arena of `arena_bytes`.
pub fn Plan::with_arena(slots~ : Array[Slot], arena_bytes~ : Int32) -> Plan {
  let peak = compute_peak(slots)
  { slots, peak_bytes: peak, arena_bytes, uses_arena: true, }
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
/// Total arena slab size in bytes (equals `peak_bytes` for `Fresh`).
pub fn Plan::arena_bytes(self : Plan) -> Int32 {
  self.arena_bytes
}

///|
/// Whether this plan packs buffers into a shared arena slab.
pub fn Plan::has_arena(self : Plan) -> Bool {
  self.uses_arena
}

///|
/// Sum of all individual slot sizes without reuse.
pub fn Plan::total_slot_bytes(self : Plan) -> Int32 {
  let mut total = 0
  for slot in self.slots {
    total = total + slot.bytes
  }
  total
}

///|
/// Verifies that no two arena-backed slots with overlapping lifetimes occupy
/// overlapping byte ranges.
pub fn Plan::verify_non_overlap(self : Plan) -> Bool {
  if !self.uses_arena {
    return true
  }
  let n = self.slots.length()
  for i in 0..<n {
    let a = self.slots[i]
    if a.aliased_from is Some(_) || a.bytes <= 0 {
      continue
    }
    if a.offset < 0 || a.offset + a.bytes > self.arena_bytes {
      return false
    }
    for j in (i + 1)..<n {
      let b = self.slots[j]
      if b.aliased_from is Some(_) || b.bytes <= 0 {
        continue
      }
      let live_overlap = a.first <= b.last && b.first <= a.last
      if live_overlap {
        let disjoint = a.offset + a.bytes <= b.offset ||
          b.offset + b.bytes <= a.offset
        if !disjoint {
          return false
        }
      }
    }
  }
  true
}

///|
/// Execution and memory watermark report produced from a `Plan`.
pub(all) struct ProfileReport {
  slot_count : Int32
  donated_count : Int32
  total_slot_bytes : Int32
  peak_bytes : Int32
  arena_bytes : Int32
  reuse_ratio : Double
}

///|
/// Computes memory reuse ratio (`total_slot_bytes / arena_bytes`) and donation
/// counts for this plan.
pub fn Plan::profile_report(self : Plan) -> ProfileReport {
  let mut donated = 0
  for slot in self.slots {
    if slot.aliased_from is Some(_) {
      donated = donated + 1
    }
  }
  let total = self.total_slot_bytes()
  let denom = if self.arena_bytes > 0 { self.arena_bytes } else { 1 }
  let ratio = if total == 0 {
    1.0
  } else {
    total.to_double() / denom.to_double()
  }
  {
    slot_count: self.slots.length(),
    donated_count: donated,
    total_slot_bytes: total,
    peak_bytes: self.peak_bytes,
    arena_bytes: self.arena_bytes,
    reuse_ratio: ratio,
  }
}

///|
/// The whole of the plan as one line: buffers, bytes, peak.
pub impl Show for Plan with fn output(self, logger) {
  logger.write_string(
    "\{self.slots.length()} buffers, \{self.peak_bytes} bytes at peak",
  )
}
