from __future__ import annotations

import array
import struct

import pytest

from btf_import.core.errors import ParseError
from btf_import.core.reader import ByteReader

DATA = bytes(range(16))


def test_little_and_big_endian_reads():
    le = ByteReader(DATA)
    assert le.u8(1) == 1 and le.u16(0) == 0x0100 and le.u32(0) == 0x03020100
    assert le.u64(8) == 0x0F0E0D0C0B0A0908 and le.i32(0) == 0x03020100
    be = le.with_order(True)
    assert be.big_endian and be.u16(0) == 0x0001 and be.u32(4) == 0x04050607 and be.u64(0) == 0x0001020304050607
    negative = ByteReader(b"\xff\xff\xff\xff")
    assert negative.i32(0) == -1 and negative.u32(0) == 0xFFFFFFFF


@pytest.mark.parametrize("reader_call", [
    lambda r: r.u8(16), lambda r: r.u16(15), lambda r: r.u32(13), lambda r: r.i32(13), lambda r: r.u64(9),
    lambda r: r.u8(-1), lambda r: r.bytes(10, 7), lambda r: r.window(0, 17), lambda r: r.require(0, -1),
    lambda r: r.cstring(16),
])
def test_every_read_is_bounds_checked(reader_call):
    with pytest.raises(ParseError):
        reader_call(ByteReader(DATA))


def test_reads_at_the_very_end_and_empty_reads():
    reader = ByteReader(DATA)
    assert reader.u8(15) == 15 and reader.u64(8) and reader.bytes(16, 0) == b"" and reader.size == 16
    reader.require(16, 0)
    window = reader.window(4, 4)
    assert isinstance(window, memoryview) and window.tobytes() == bytes([4, 5, 6, 7])


def test_cstring_is_bounded():
    reader = ByteReader(b"abc\x00defgh")
    assert reader.cstring(0) == b"abc" and reader.cstring(3) == b""
    assert reader.cstring(4) is None  # no NUL before the end
    assert reader.cstring(0, limit=3) is None and reader.cstring(0, limit=4) == b"abc"


def test_construction_checks_its_input():
    with pytest.raises(TypeError):
        ByteReader("text")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ByteReader(DATA).u32("0")  # type: ignore[arg-type]
    words = memoryview(array.array("I", [1, 2]))
    assert ByteReader(words).size == 8
    assert ByteReader(bytearray(b"\x01\x02")).u16(0) == 0x0201


def test_unpack_reads_a_layout_with_the_same_bounds_checks():
    r = ByteReader(bytes(range(8)))
    assert r.unpack(struct.Struct("<HH"), 4) == (0x0504, 0x0706)
    assert r.unpack(struct.Struct(">I"), 0) == (0x00010203,)
    with pytest.raises(ParseError):
        r.unpack(struct.Struct("<Q"), 4)
    with pytest.raises(TypeError):
        r.unpack("<H", 0)  # type: ignore[arg-type]
