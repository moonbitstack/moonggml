// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Where the numbers live. A tensor names its storage instead of owning an
// array, so the same tensor description works for a host buffer and for a
// device buffer that never enters host memory. The byte accessors below are the
// only place that assumes an order: little endian, the order every file format
// in this family writes and every target this library builds for uses.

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
  image[at].to_int()
}

///|
/// One byte, as a number from -128 to 127.
pub fn read_i8(image : FixedArray[Byte], at : Int32) -> Int32 {
  let v = image[at].to_int()
  if v >= 128 {
    v - 256
  } else {
    v
  }
}

///|
/// Two bytes, little endian.
pub fn read_u16_le(image : FixedArray[Byte], at : Int32) -> Int32 {
  image[at].to_int() | (image[at + 1].to_int() << 8)
}

///|
/// Four bytes, little endian.
pub fn read_u32_le(image : FixedArray[Byte], at : Int32) -> UInt32 {
  image[at].to_uint() |
  (image[at + 1].to_uint() << 8) |
  (image[at + 2].to_uint() << 16) |
  (image[at + 3].to_uint() << 24)
}

///|
/// Sixteen bits of a 16-bit float pattern, as its number.
pub fn read_f16(image : FixedArray[Byte], at : Int32) -> Float {
  f16_to_f32(read_u16_le(image, at))
}

///|
/// The float at element `index`.
pub fn read_f32_at(image : FixedArray[Byte], index : Int32) -> Float {
  Float::reinterpret_from_int(
    read_u32_le(image, index * 4).reinterpret_as_int(),
  )
}

///|
/// The 32-bit integer at element `index`.
pub fn read_i32_at(image : FixedArray[Byte], index : Int32) -> Int32 {
  read_u32_le(image, index * 4).reinterpret_as_int()
}

///|
/// Writes one byte.
pub fn write_u8(image : FixedArray[Byte], at : Int32, value : Int32) -> Unit {
  image[at] = (value & 0xFF).to_byte()
}

///|
/// Writes two bytes, little endian.
pub fn write_u16_le(
  image : FixedArray[Byte],
  at : Int32,
  value : Int32,
) -> Unit {
  image[at] = (value & 0xFF).to_byte()
  image[at + 1] = ((value >> 8) & 0xFF).to_byte()
}

///|
/// Writes four bytes, little endian.
pub fn write_u32_le(
  image : FixedArray[Byte],
  at : Int32,
  value : UInt32,
) -> Unit {
  image[at] = (value & 0xFFU).reinterpret_as_int().to_byte()
  image[at + 1] = ((value >> 8) & 0xFFU).reinterpret_as_int().to_byte()
  image[at + 2] = ((value >> 16) & 0xFFU).reinterpret_as_int().to_byte()
  image[at + 3] = ((value >> 24) & 0xFFU).reinterpret_as_int().to_byte()
}

///|
/// Writes the float at element `index`.
pub fn write_f32_at(
  image : FixedArray[Byte],
  index : Int32,
  value : Float,
) -> Unit {
  write_u32_le(
    image,
    index * 4,
    value.reinterpret_as_int().reinterpret_as_uint(),
  )
}

///|
/// Writes the 32-bit integer at element `index`.
pub fn write_i32_at(
  image : FixedArray[Byte],
  index : Int32,
  value : Int32,
) -> Unit {
  write_u32_le(image, index * 4, value.reinterpret_as_uint())
}
