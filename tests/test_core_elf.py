from __future__ import annotations

import struct
import zlib

import pytest

from btf_import.core import elf
from btf_import.core.errors import AnalysisCancelled, LimitError, ParseError

from btfgen import SHT_NOBITS, elf_file, kernel_corpus

BTF = kernel_corpus().data
BASE = b"\x9f\xeb\x01\x00base"


def reader(data: bytes):
    return lambda offset, length: data[offset:offset + length]


@pytest.mark.parametrize("wide", [True, False])
@pytest.mark.parametrize("big_endian", [False, True])
def test_sections_of_every_class_and_byte_order(wide, big_endian):
    data = elf_file([(".text", b"\x90" * 32), (".BTF", BTF), (".BTF.base", BASE)], wide=wide, big_endian=big_endian)
    found = elf.find_sections(reader(data), len(data))
    assert set(found) == {".BTF", ".BTF.base"}
    ref = found[".BTF"]
    assert (ref.wide, ref.big_endian, ref.compressed, ref.size) == (wide, big_endian, False, len(BTF))
    assert elf.extract(reader(data), ref, 1 << 20) == BTF
    assert elf.extract(reader(data), found[".BTF.base"], 1 << 20) == BASE
    assert elf.find_sections(reader(data), len(data), names=(".text",))[".text"].size == 32


def test_extended_section_numbering():
    data = elf_file([(".BTF", BTF)], xindex=True)
    assert struct.unpack_from("<H", data, 0x3C)[0] == 0 and struct.unpack_from("<H", data, 0x3E)[0] == 0xFFFF
    found = elf.find_sections(reader(data), len(data))
    assert elf.extract(reader(data), found[".BTF"], 1 << 20) == BTF


@pytest.mark.parametrize("wide", [True, False])
def test_zlib_compressed_sections(wide):
    data = elf_file([(".BTF", BTF)], compress=(".BTF",), wide=wide)
    ref = elf.find_sections(reader(data), len(data))[".BTF"]
    assert ref.compressed and elf.extract(reader(data), ref, 1 << 20) == BTF
    with pytest.raises(LimitError):
        elf.extract(reader(data), ref, len(BTF) - 1)
    with pytest.raises(LimitError):
        elf.extract(reader(data), ref, 8)


def test_zstd_and_unknown_compression_are_refused():
    data = elf_file([(".BTF", BTF)], zstd=(".BTF",))
    ref = elf.find_sections(reader(data), len(data))[".BTF"]
    with pytest.raises(ParseError, match="zstd-compressed section not supported"):
        elf.extract(reader(data), ref, 1 << 20)
    blob = bytearray(data)
    struct.pack_into("<I", blob, ref.offset, 7)
    with pytest.raises(ParseError, match="unknown section compression 7"):
        elf.extract(reader(bytes(blob)), ref, 1 << 20)


def test_broken_compressed_sections():
    data = elf_file([(".BTF", BTF)], compress=(".BTF",))
    ref = elf.find_sections(reader(data), len(data))[".BTF"]
    blob = bytearray(data)
    struct.pack_into("<Q", blob, ref.offset + 8, len(BTF) + 1)  # ch_size disagrees
    with pytest.raises(ParseError, match="inflates to"):
        elf.extract(reader(bytes(blob)), ref, 1 << 20)
    blob = bytearray(data)
    blob[ref.offset + 24:ref.offset + 32] = b"\xff" * 8  # corrupt deflate data
    with pytest.raises(ParseError, match="corrupt zlib data"):
        elf.extract(reader(bytes(blob)), ref, 1 << 20)
    stream = zlib.compress(BTF)
    short = elf.SectionRef(".BTF", 0, 24 + len(stream) // 2, elf.SHF_COMPRESSED, True)
    head = struct.pack("<IIQQ", 1, 0, len(BTF), 1)
    with pytest.raises(ParseError, match="truncated zlib data"):
        elf.extract(reader(head + stream), short, 1 << 20)
    tiny = elf.SectionRef(".BTF", 0, 10, elf.SHF_COMPRESSED, True)
    with pytest.raises(ParseError, match="shorter than its header"):
        elf.extract(reader(b"\x00" * 10), tiny, 1 << 20)


def test_nobits_sections_and_missing_names_are_skipped():
    data = elf_file([(".BTF", b"", SHT_NOBITS), (".other", BTF)])
    assert elf.find_sections(reader(data), len(data)) == {}


def test_plain_section_limit():
    data = elf_file([(".BTF", BTF)])
    ref = elf.find_sections(reader(data), len(data))[".BTF"]
    with pytest.raises(LimitError):
        elf.extract(reader(data), ref, 10)


@pytest.mark.parametrize("patch, message", [
    (lambda d: d.__setitem__(slice(0, 4), b"\x7fELG"), "no ELF magic"),
    (lambda d: d.__setitem__(4, 3), "unknown ELF class"),
    (lambda d: struct.pack_into("<Q", d, 0x28, 0), "no section headers"),
    (lambda d: struct.pack_into("<H", d, 0x3A, 16), "below 64"),
    (lambda d: struct.pack_into("<Q", d, 0x28, 1 << 40), "start past the end"),
    (lambda d: struct.pack_into("<H", d, 0x3C, 0xFFF0), "run past the end"),
    (lambda d: struct.pack_into("<H", d, 0x3E, 200), "is not a section"),
])
def test_header_checks(patch, message):
    data = bytearray(elf_file([(".BTF", BTF)]))
    patch(data)
    with pytest.raises(ParseError, match=message):
        elf.find_sections(reader(bytes(data)), len(data))


def test_sections_and_name_tables_outside_the_file():
    data = elf_file([(".BTF", BTF)])
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    blob = bytearray(data)
    struct.pack_into("<Q", blob, shoff + 64 + 32, 1 << 30)  # .BTF sh_size
    with pytest.raises(ParseError, match="runs past the end"):
        elf.find_sections(reader(bytes(blob)), len(blob))
    blob = bytearray(data)
    struct.pack_into("<Q", blob, shoff + 2 * 64 + 24, 1 << 30)  # .shstrtab sh_offset
    with pytest.raises(ParseError, match="section-name table is outside"):
        elf.find_sections(reader(bytes(blob)), len(blob))


def test_short_reads_and_tiny_files():
    data = elf_file([(".BTF", BTF)])
    with pytest.raises(ParseError, match="short read"):
        elf.find_sections(lambda offset, length: data[offset:offset + length // 2], len(data))
    with pytest.raises(ParseError, match="too short"):
        elf.find_sections(reader(b"\x7fELF"), 4)
    with pytest.raises(ParseError, match="short read"):
        elf.find_sections(lambda offset, length: None, len(data))


def test_section_caps(monkeypatch):
    data = elf_file([(".BTF", BTF)])
    monkeypatch.setattr(elf, "MAX_SECTIONS", 2)
    with pytest.raises(LimitError):
        elf.find_sections(reader(data), len(data))
    monkeypatch.setattr(elf, "MAX_SECTIONS", 1 << 20)
    monkeypatch.setattr(elf, "MAX_SHSTRTAB", 4)
    with pytest.raises(LimitError):
        elf.find_sections(reader(data), len(data))


def test_unterminated_and_duplicate_names():
    data = elf_file([(".BTF", BTF), (".BTF", b"second")])
    found = elf.find_sections(reader(data), len(data))
    assert elf.extract(reader(data), found[".BTF"], 1 << 20) == BTF  # the first one wins
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    blob = bytearray(data)
    struct.pack_into("<I", blob, shoff + 64, 1 << 20)  # .BTF's name offset past the table
    assert ".BTF" in elf.find_sections(reader(bytes(blob)), len(blob))  # the second .BTF remains
    strtab = elf.find_sections(reader(data), len(data), names=(".shstrtab",))[".shstrtab"]
    blob = bytearray(data)
    blob[strtab.offset:strtab.offset + strtab.size] = b"x" * strtab.size  # no NUL anywhere
    assert elf.find_sections(reader(bytes(blob)), len(blob)) == {}


def test_a_lying_compression_header_cannot_inflate_past_the_limit():
    payload = zlib.compress(bytes(5000))
    data = struct.pack("<IIQQ", 1, 0, 10, 1) + payload
    ref = elf.SectionRef(".BTF", 0, len(data), elf.SHF_COMPRESSED, True)
    with pytest.raises(LimitError, match="inflates to more than 100 bytes"):
        elf.extract(reader(data), ref, 100)
    narrow = elf_file([(".BTF", BTF)], wide=True)[:0x3A]
    with pytest.raises(ParseError, match="too short for an ELF64 header"):
        elf.find_sections(reader(narrow), len(narrow))


def test_the_section_table_is_read_in_chunks(monkeypatch):
    data = elf_file([(".text", b"\x90" * 32), (".BTF", BTF), (".BTF.base", BTF[:64])], wide=False, big_endian=True)
    reads = []

    def counting(offset, length):
        reads.append(length)
        return data[offset:offset + length]

    monkeypatch.setattr(elf, "_TABLE_CHUNK", 64)
    found = elf.find_sections(counting, len(data))
    assert set(found) == {".BTF", ".BTF.base"} and found[".BTF"].big_endian and not found[".BTF"].wide
    shnum = struct.unpack_from(">H", data, 0x30)[0]
    assert 40 in reads and shnum * 40 not in reads  # one 40-byte entry per read, never the whole table
    with pytest.raises(AnalysisCancelled):
        elf.find_sections(reader(data), len(data), should_cancel=lambda: True)


def test_running_out_of_memory_while_inflating_is_a_limit(monkeypatch):
    data = elf_file([(".BTF", BTF)], compress=(".BTF",))
    ref = elf.find_sections(reader(data), len(data))[".BTF"]

    class Hungry:
        def decompress(self, data, max_length=0):
            raise MemoryError

    monkeypatch.setattr(elf.zlib, "decompressobj", lambda: Hungry())
    with pytest.raises(LimitError, match="not enough memory to inflate section .BTF"):
        elf.extract(reader(data), ref, 1 << 20)


def test_a_zstd_section_says_how_to_go_on():
    data = elf_file([(".BTF", BTF)], zstd=(".BTF",))
    ref = elf.find_sections(reader(data), len(data))[".BTF"]
    with pytest.raises(ParseError, match=r"not supported \(\.BTF\): this Python has no zstd decoder; decompress"):
        elf.extract(reader(data), ref, 1 << 20)
