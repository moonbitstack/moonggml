// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A request this package cannot honour: an unknown type code, a shape that
/// does not fill whole blocks, a tensor whose numbers are not on the host.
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
