// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Where the numbers live. A tensor names its storage instead of owning an
// array, so the same tensor description works for a host buffer and for a
// device buffer that never enters host memory. Fixed-width little-endian
// encoding/decoding is delegated to `@moonvar/fixed` and `@moonvar/slice`.

///|
/// Which memory domain a `Storage` resides in.
#derive(Eq, @debug.Debug)
pub(all) enum DeviceKind {
  Host
  Wgpu
  Wnpu
  Custom(String)
}

///|
/// A place a tensor's bytes can live.
///
/// A host buffer hands out its image directly; a device buffer does not, and a
/// backend moves bytes in and out of it through `Backend`.
pub(open) trait Storage {
  fn byte_len(Self) -> Int32

  ///|
  /// The bytes as the host sees them, or `None` when the payload stays on a
  /// device.
  fn host_image(Self) -> FixedArray[Byte]?

  ///|
  /// Which device domain owns this storage.
  fn device_kind(Self) -> DeviceKind = _
}

///|
impl Storage with fn device_kind(_self) {
  Host
}

///|
/// A buffer in host memory.
pub struct HostStorage {
  image : FixedArray[Byte]
}

///|
/// A host buffer of `byte_len` zeroed bytes.
pub fn HostStorage::new(byte_len~ : Int32) -> HostStorage {
  { image: FixedArray::make(byte_len, b'\x00'), }
}

///|
/// A host buffer over an image the caller already owns. The image is used as
/// it is, not copied.
pub fn HostStorage::of_image(image~ : FixedArray[Byte]) -> HostStorage {
  { image, }
}

///|
/// A host buffer holding a copy of `bytes`.
pub fn HostStorage::of_bytes(bytes~ : Bytes) -> HostStorage {
  { image: bytes.to_fixedarray(), }
}

///|
/// The image, for a caller that already knows the storage is on the host.
pub fn HostStorage::image(self : HostStorage) -> FixedArray[Byte] {
  self.image
}

///|
/// A copy of the bytes.
pub fn HostStorage::bytes(self : HostStorage) -> Bytes {
  Bytes::from_array(self.image)
}

///|
pub impl Storage for HostStorage with fn byte_len(self) {
  self.image.length()
}

///|
pub impl Storage for HostStorage with fn host_image(self) {
  Some(self.image)
}

///|
/// One byte, as a number from 0 to 255.
pub fn read_u8(image : FixedArray[Byte], at : Int32) -> Int32 {
  @slice.MutByteSlice::of(image).get_u8(at) catch {
    _ => 0
  }
}

///|
/// One byte, as a number from -128 to 127.
pub fn read_i8(image : FixedArray[Byte], at : Int32) -> Int32 {
  @slice.MutByteSlice::of(image).get_i8(at) catch {
    _ => 0
  }
}

///|
/// Two bytes, little endian.
pub fn read_u16_le(image : FixedArray[Byte], at : Int32) -> Int32 {
  @slice.MutByteSlice::of(image).get_u16(at, order=@fixed.Little) catch {
    _ => 0
  }
}

///|
/// Four bytes, little endian.
pub fn read_u32_le(image : FixedArray[Byte], at : Int32) -> UInt32 {
  @slice.MutByteSlice::of(image).get_u32(at, order=@fixed.Little) catch {
    _ => 0U
  }
}

///|
/// Sixteen bits of a 16-bit float pattern, as its number.
pub fn read_f16(image : FixedArray[Byte], at : Int32) -> Float {
  f16_to_f32(read_u16_le(image, at))
}

///|
/// The float at element `index`.
pub fn read_f32_at(image : FixedArray[Byte], index : Int32) -> Float {
  @slice.MutByteSlice::of(image).get_f32(index * 4, order=@fixed.Little) catch {
    _ => 0.0F
  }
}

///|
/// The 32-bit integer at element `index`.
pub fn read_i32_at(image : FixedArray[Byte], index : Int32) -> Int32 {
  @slice.MutByteSlice::of(image).get_i32(index * 4, order=@fixed.Little) catch {
    _ => 0
  }
}

///|
/// Writes one byte.
pub fn write_u8(image : FixedArray[Byte], at : Int32, value : Int32) -> Unit {
  @slice.MutByteSlice::of(image).put_u8(at, value & 0xFF) catch {
    _ => ()
  }
}

///|
/// Writes two bytes, little endian.
pub fn write_u16_le(
  image : FixedArray[Byte],
  at : Int32,
  value : Int32,
) -> Unit {
  @slice.MutByteSlice::of(image).put_u16(
    at,
    value & 0xFFFF,
    order=@fixed.Little,
  ) catch {
    _ => ()
  }
}

///|
/// Writes four bytes, little endian.
pub fn write_u32_le(
  image : FixedArray[Byte],
  at : Int32,
  value : UInt32,
) -> Unit {
  @slice.MutByteSlice::of(image).put_u32(at, value, order=@fixed.Little) catch {
    _ => ()
  }
}

///|
/// Writes the float at element `index`.
pub fn write_f32_at(
  image : FixedArray[Byte],
  index : Int32,
  value : Float,
) -> Unit {
  @slice.MutByteSlice::of(image).put_f32(index * 4, value, order=@fixed.Little) catch {
    _ => ()
  }
}

///|
/// Writes the 32-bit integer at element `index`.
pub fn write_i32_at(
  image : FixedArray[Byte],
  index : Int32,
  value : Int32,
) -> Unit {
  @slice.MutByteSlice::of(image).put_i32(index * 4, value, order=@fixed.Little) catch {
    _ => ()
  }
}
