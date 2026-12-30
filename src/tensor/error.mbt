// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A request this package cannot honour: an unknown type code, a shape that
/// does not fill whole blocks, a tensor whose numbers are not on the host.
#derive(@debug.Debug)
pub(all) suberror Refused {
  Refused(String)
}

///|
/// What was refused, in the words the check used.
pub impl Show for Refused with fn output(self, logger) {
  match self {
    Refused(message) => logger.write_string(message)
  }
}

///|
/// A configured resource limit (such as an arena byte budget) was exceeded.
#derive(@debug.Debug)
pub(all) suberror Exceeded {
  Exceeded(limit~ : Int32, got~ : Int32, what~ : String)
}

///|
pub impl Show for Exceeded with fn output(self, logger) {
  match self {
    Exceeded(limit~, got~, what~) =>
      logger.write_string("\{what} exceeded limit \{limit} (got \{got})")
  }
}

///|
/// An internal invariant or backend contract was broken.
#derive(@debug.Debug)
pub(all) suberror Broken {
  Broken(String)
}

///|
pub impl Show for Broken with fn output(self, logger) {
  match self {
    Broken(message) => logger.write_string(message)
  }
}

///|
pub impl @moonward.ErrorClassified for Refused with fn error_class(_self) {
  @moonward.Refused
}

///|
pub impl @moonward.ErrorClassified for Exceeded with fn error_class(_self) {
  @moonward.Exceeded
}

///|
pub impl @moonward.ErrorClassified for Broken with fn error_class(_self) {
  @moonward.Broken
}
