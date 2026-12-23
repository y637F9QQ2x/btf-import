from __future__ import annotations

import sys
import tarfile

import pytest

from btf_import.core import archive
from btf_import.core.errors import AnalysisCancelled, LimitError, ParseError

from btfgen import BtfBuilder, elf_file, gzip_bytes, kernel_corpus, tar_bytes, xz_bytes

BTF = kernel_corpus().data
LIMIT = 1 << 20


def test_container_kinds():
    assert archive.container_kind(BTF) == "btf"
    assert archive.container_kind(kernel_corpus(big_endian=True).data) == "btf"
    assert archive.container_kind(elf_file([(".BTF", BTF)])) == "elf"
    assert archive.container_kind(xz_bytes(BTF)) == "xz"
    assert archive.container_kind(gzip_bytes(BTF)) == "gzip"
    assert archive.container_kind(tar_bytes([("a.btf", BTF)])) == "tar"
    assert archive.container_kind(b"hello world" * 100) == "unknown"
    broken = bytearray(tar_bytes([("a.btf", BTF)]))
    broken[148:156] = b"0000000\x00"
    assert archive.container_kind(bytes(broken)) == "unknown"


def test_xz_single_and_concatenated_streams():
    assert archive.decompress_xz(xz_bytes(BTF), LIMIT) == BTF
    joined = xz_bytes(b"first") + b"\x00" * 8 + xz_bytes(b"second")
    assert archive.decompress_xz(joined, LIMIT) == b"firstsecond"
    assert archive.decompress_xz(xz_bytes(b"data") + b"trailing junk", LIMIT) == b"data"
    assert archive.decompress_xz(memoryview(xz_bytes(b"view")), LIMIT) == b"view"


def test_xz_errors_and_caps(monkeypatch):
    stream = xz_bytes(BTF)
    with pytest.raises(ParseError, match="truncated xz stream"):
        archive.decompress_xz(stream[:len(stream) // 2], LIMIT)
    with pytest.raises(ParseError, match="corrupt xz data"):
        archive.decompress_xz(stream[:8] + bytes([stream[8] ^ 0xFF]) + stream[9:], LIMIT)  # stream header CRC
    with pytest.raises(LimitError):
        archive.decompress_xz(xz_bytes(bytes(1 << 16)), 1 << 10)
    monkeypatch.setattr(archive, "MAX_STREAMS", 2)
    with pytest.raises(LimitError, match="more than 2 xz streams"):
        archive.decompress_xz(xz_bytes(b"a") * 3, LIMIT)


def test_gzip_members_and_errors(monkeypatch):
    assert archive.decompress_gzip(gzip_bytes(BTF), LIMIT) == BTF
    assert archive.decompress_gzip(gzip_bytes(b"one") + gzip_bytes(b"two"), LIMIT) == b"onetwo"
    assert archive.decompress_gzip(gzip_bytes(b"x") + b"\x00\x00junk", LIMIT) == b"x"
    stream = gzip_bytes(BTF)
    with pytest.raises(ParseError, match="truncated gzip stream"):
        archive.decompress_gzip(stream[:len(stream) // 2], LIMIT)
    with pytest.raises(ParseError, match="corrupt gzip data"):
        archive.decompress_gzip(b"\x1f\x8b\x09" + stream[3:], LIMIT)
    with pytest.raises(LimitError):
        archive.decompress_gzip(gzip_bytes(bytes(1 << 16)), 1 << 10)
    monkeypatch.setattr(archive, "MAX_STREAMS", 2)
    with pytest.raises(LimitError, match="more than 2 gzip members"):
        archive.decompress_gzip(gzip_bytes(b"a") * 3, LIMIT)


@pytest.mark.parametrize("fmt", [tarfile.GNU_FORMAT, tarfile.PAX_FORMAT, tarfile.USTAR_FORMAT])
def test_tar_formats_and_long_names(fmt):
    long_name = "dir/" + "x" * 120 + ".btf" if fmt != tarfile.USTAR_FORMAT else "a" * 90 + "/" + "b" * 60 + ".btf"
    members = archive.tar_members(tar_bytes([("short.btf", BTF), (long_name, b"two")], fmt=fmt), LIMIT)
    assert members == [("short.btf", BTF), (long_name, b"two")]


def _header(name: bytes, size_field: bytes, typeflag: bytes = b"0") -> bytes:
    block = bytearray(512)
    block[:len(name)] = name
    block[124:136] = size_field
    block[156:157] = typeflag
    block[257:263] = b"ustar\x00"
    block[148:156] = b" " * 8
    block[148:156] = f"{sum(block):06o}\x00 ".encode()
    return bytes(block)


def test_tar_base256_sizes_and_bad_sizes():
    payload = b"z" * 10
    base256 = bytes([0x80]) + (10).to_bytes(11, "big")
    data = _header(b"big.btf", base256) + payload.ljust(512, b"\x00") + bytes(1024)
    assert archive.tar_members(data, LIMIT) == [("big.btf", payload)]
    negative = _header(b"neg", b"\xff" * 12) + bytes(1024)
    with pytest.raises(ParseError, match="negative tar member size"):
        archive.tar_members(negative, LIMIT)
    junk = _header(b"bad", b"12x4\x00\x00\x00\x00\x00\x00\x00\x00") + bytes(1024)
    with pytest.raises(ParseError, match="invalid tar member size"):
        archive.tar_members(junk, LIMIT)
    past = _header(b"past", b"%011o\x00" % 100000) + bytes(1024)
    with pytest.raises(ParseError, match="runs past the end"):
        archive.tar_members(past, LIMIT)


def test_tar_damage_and_caps():
    good = tar_bytes([("a.btf", BTF), ("b.txt", b"b")])
    broken_first = bytearray(good)
    broken_first[0] ^= 0xFF
    with pytest.raises(ParseError, match="invalid tar header"):
        archive.tar_members(bytes(broken_first), LIMIT)
    first_len = 512 + (len(BTF) + 511) // 512 * 512
    damaged_tail = bytearray(good)
    damaged_tail[first_len] ^= 0xFF
    assert archive.tar_members(bytes(damaged_tail), LIMIT) == [("a.btf", BTF)]
    many = tar_bytes([(f"m{n}", b"x") for n in range(6)])
    with pytest.raises(LimitError, match="more than 5 tar members"):
        archive.tar_members(many, LIMIT, max_members=5)
    with pytest.raises(LimitError, match="tar members larger"):
        archive.tar_members(good, 100)
    directory = _header(b"dir/", b"%011o\x00" % 0, b"5") + _header(b"f", b"%011o\x00" % 1) + b"q".ljust(512, b"\x00")
    assert archive.tar_members(directory + bytes(1024), LIMIT) == [("f", b"q")]


def test_pax_records_are_parsed_defensively():
    assert archive._pax_path(b"20 path=long/name.x\n") == "long/name.x"
    assert archive._pax_path(b"13 mtime=1.0\n18 path=other.btf\n") == "other.btf"
    assert archive._pax_path(b"junk") is None and archive._pax_path(b"99 path=x\n") is None
    assert archive._pax_path(b"3 p\n") is None


def test_unpack_btfhub_style_archives():
    small = BtfBuilder()
    small.int_("int", 4)
    other = small.build()
    payloads = archive.unpack(xz_bytes(tar_bytes([("notes.txt", b"hello"), ("small.btf", other),
                                                   ("5.4.0-1-generic.btf", BTF)])), LIMIT)
    assert [name for name, _data in payloads] == ["5.4.0-1-generic.btf", "small.btf"]
    assert payloads[0][1] == BTF
    assert archive.unpack(gzip_bytes(BTF), LIMIT) == [("", BTF)]
    assert archive.unpack(tar_bytes([("x/vmlinux", elf_file([(".BTF", BTF)]))]), LIMIT)[0][0] == "x/vmlinux"
    assert archive.unpack(BTF, LIMIT) == [("", BTF)]
    gz_in_tar = tar_bytes([("vmlinux.btf.gz", gzip_bytes(BTF))])
    assert archive.unpack(gz_in_tar, LIMIT) == [("vmlinux.btf", BTF)]  # two container levels
    with pytest.raises(ParseError, match="no BTF or ELF data inside the xz container"):
        archive.unpack(xz_bytes(gz_in_tar), LIMIT)  # a third container level is not opened
    assert archive.unpack(xz_bytes(gzip_bytes(BTF)), LIMIT) == [("", BTF)]
    with pytest.raises(ParseError, match="not BTF, ELF, xz, gzip or tar data"):
        archive.unpack(b"plain text", LIMIT)
    with pytest.raises(ParseError, match="no BTF or ELF data"):
        archive.unpack(xz_bytes(b"plain text"), LIMIT)


def test_xz_output_in_pieces_and_a_corrupt_second_stream(monkeypatch):
    monkeypatch.setattr(archive, "_OUT_CHUNK", 64)
    monkeypatch.setattr(archive, "_IN_CHUNK", 32)
    assert archive.decompress_xz(xz_bytes(BTF), LIMIT) == BTF
    assert archive.decompress_gzip(gzip_bytes(BTF), LIMIT) == BTF
    second = archive.XZ_MAGIC + b"\x00\x04" + b"\xff" * 40
    assert archive.decompress_xz(xz_bytes(b"first") + second, LIMIT) == b"first"
    padded = gzip_bytes(b"one") + bytes(100) + gzip_bytes(b"two")
    assert archive.decompress_gzip(padded, LIMIT) == b"onetwo"


def test_one_budget_covers_every_level_of_an_archive():
    budget = archive.Budget(1 << 20)
    assert budget.room() == 1 << 20
    with pytest.raises(LimitError, match="too much"):
        budget.take((1 << 20) + 1, "too much")
    budget.give_back(1 << 30)
    assert budget.left == budget.limit
    with pytest.raises(ValueError):
        archive.Budget(-1)
    member = xz_bytes(bytes(1 << 12))
    shared = archive.Budget(3 << 12)
    with pytest.raises(LimitError):  # each member fits alone; together they do not
        archive.unpack(tar_bytes([(f"m{n}.xz", member) for n in range(8)]), shared)
    assert archive.unpack(tar_bytes([("a.btf", BTF)]), archive.Budget(LIMIT))[0][1] == BTF


def test_a_later_stream_cut_short_is_ignored_with_its_output():
    assert archive.decompress_xz(xz_bytes(b"first") + xz_bytes(b"second" * 100)[:-12], LIMIT) == b"first"
    assert archive.decompress_gzip(gzip_bytes(b"one") + gzip_bytes(b"two" * 1000)[:-20], LIMIT) == b"one"
    with pytest.raises(ParseError, match="truncated gzip stream"):
        archive.decompress_gzip(gzip_bytes(b"two" * 1000)[:-20], LIMIT)


class _Stuck:
    """A decoder that neither takes input nor gives output."""

    eof = False
    needs_input = False
    unused_data = b""
    unconsumed_tail = b""

    def __init__(self, *args, **kwargs):
        pass

    def decompress(self, data, max_length=-1):
        self.unconsumed_tail = data
        return b""


class _Hungry(_Stuck):
    def decompress(self, data, max_length=-1):
        raise MemoryError


def test_stuck_decoders_and_memory_errors(monkeypatch):
    import lzma

    monkeypatch.setattr(lzma, "LZMADecompressor", _Stuck)
    with pytest.raises(ParseError, match="truncated xz stream"):
        archive.decompress_xz(xz_bytes(b"x"), LIMIT)
    monkeypatch.setattr(lzma, "LZMADecompressor", _Hungry)
    with pytest.raises(LimitError, match="not enough memory to decompress the xz data"):
        archive.decompress_xz(xz_bytes(b"x"), LIMIT)
    monkeypatch.setattr(archive.zlib, "decompressobj", lambda wbits=15: _Stuck())
    with pytest.raises(ParseError, match="makes no progress"):
        archive.decompress_gzip(gzip_bytes(b"x"), LIMIT)
    monkeypatch.setattr(archive.zlib, "decompressobj", lambda wbits=15: _Hungry())
    with pytest.raises(LimitError, match="not enough memory to decompress the gzip data"):
        archive.decompress_gzip(gzip_bytes(b"x"), LIMIT)

    def out_of_memory(*args):
        raise MemoryError

    monkeypatch.setattr(archive, "_unpack", out_of_memory)
    with pytest.raises(LimitError, match="not enough memory to unpack"):
        archive.unpack(tar_bytes([("a.btf", BTF)]), LIMIT)


def test_a_stuck_later_member_is_ignored(monkeypatch):
    real = archive.zlib.decompressobj
    made = []

    def second_is_stuck(wbits=15):
        made.append(1)
        return real(wbits) if len(made) == 1 else _Stuck()

    monkeypatch.setattr(archive.zlib, "decompressobj", second_is_stuck)
    assert archive.decompress_gzip(gzip_bytes(b"one") + gzip_bytes(b"two"), LIMIT) == b"one"


def test_without_lzma_everything_but_xz_still_works(monkeypatch):
    monkeypatch.setitem(sys.modules, "lzma", None)
    with pytest.raises(ParseError, match="xz support is not available"):
        archive.decompress_xz(b"\xfd7zXZ\x00" + bytes(32), LIMIT)
    assert archive.unpack(gzip_bytes(BTF), LIMIT) == [("", BTF)]
    assert archive.unpack(tar_bytes([("a.btf", BTF)]), LIMIT) == [("a.btf", BTF)]


def test_every_container_level_can_be_cancelled():
    stop = lambda: True  # noqa: E731
    for call in (lambda: archive.decompress_xz(xz_bytes(BTF), LIMIT, stop),
                 lambda: archive.decompress_gzip(gzip_bytes(BTF), LIMIT, stop),
                 lambda: archive.tar_members(tar_bytes([("a.btf", BTF)]), LIMIT, should_cancel=stop),
                 lambda: archive.unpack(xz_bytes(BTF), LIMIT, stop),
                 lambda: archive.decompress_xz(xz_bytes(BTF), archive.Budget(LIMIT), stop)):
        with pytest.raises(AnalysisCancelled):
            call()


def test_payloads_per_input_are_capped(monkeypatch):
    monkeypatch.setattr(archive, "MAX_PAYLOADS", 2)
    found = archive.unpack(tar_bytes([(f"{n}.btf", BTF) for n in range(5)]), LIMIT)
    assert [name for name, _data in found] == ["0.btf", "1.btf"]


def test_the_payload_cap_is_noted_and_never_drops_a_btf_member_for_another(monkeypatch):
    monkeypatch.setattr(archive, "MAX_PAYLOADS", 2)
    notes = []
    found = archive.unpack(tar_bytes([(f"{n}.btf", BTF) for n in range(5)]), LIMIT, notes=notes)
    assert [name for name, _data in found] == ["0.btf", "1.btf"]
    assert notes == ["at least 3 archive members were not read: only the first 2 BTF or ELF payloads of an input "
                     "are considered"]
    members = [("vmlinux", elf_file([(".BTF", BTF)])), ("raw", BTF), ("late.btf", BTF), ("later.btf.xz", xz_bytes(BTF))]
    notes = []
    found = archive.unpack(tar_bytes(members), LIMIT, notes=notes)
    assert sorted(name for name, _data in found) == ["late.btf", "later.btf"]
    assert notes and notes[0].startswith("at least 2 archive members were not read")
    notes = []
    assert len(archive.unpack(tar_bytes([("a.btf", BTF), ("b.btf", BTF)]), LIMIT, notes=notes)) == 2
    assert notes == []  # exactly at the cap, nothing is left unread


def test_later_streams_that_are_ignored_are_noted(monkeypatch):
    first = xz_bytes(BTF)
    for tail, why in ((b"\xfd7zXZ\x00" + bytes(40), "corrupt xz data"), (xz_bytes(BTF)[:-12], "it is cut short")):
        notes = []
        assert archive.decompress_xz(first + tail, LIMIT, notes=notes) == BTF
        assert len(notes) == 1 and notes[0].startswith(f"xz stream 2 at offset {len(first):#x} was ignored")
        assert why in notes[0]
    assert archive.decompress_xz(first + b"trailing junk", LIMIT, notes=(none := [])) == BTF and none == []
    big_dictionary = lzma_bytes(b"second", preset=9)  # a 64 MiB dictionary
    small = lzma_bytes(BTF, preset=0)
    monkeypatch.setattr(archive, "XZ_MEMLIMIT", 16 << 20)
    notes = []
    assert archive.decompress_xz(small + big_dictionary, LIMIT, notes=notes) == BTF
    assert "needs more than 16 MiB of memory" in notes[0] and "corrupt" not in notes[0]
    monkeypatch.undo()
    head = gzip_bytes(BTF)
    for tail, why in ((b"\x1f\x8b\x08\x00" + bytes(40), "corrupt gzip data"), (gzip_bytes(BTF)[:-12], "cut short")):
        notes = []
        assert archive.decompress_gzip(head + tail, LIMIT, notes=notes) == BTF
        assert len(notes) == 1 and notes[0].startswith(f"gzip member 2 at offset {len(head):#x} was ignored")
        assert why in notes[0]
    assert archive.decompress_xz(first + first[:-12], LIMIT) == BTF  # without a notes list nothing changes
    notes = []
    assert archive.unpack(xz_bytes(tar_bytes([("a.btf", BTF)])) + first[:-12], LIMIT, notes=notes)[0][0] == "a.btf"
    assert len(notes) == 1 and "xz stream 2" in notes[0]
    with pytest.raises(ParseError, match="no BTF or ELF data inside the xz container; xz stream 2 at offset"):
        archive.unpack(xz_bytes(b"plain text") + first[:-12], LIMIT)


def test_a_stuck_later_gzip_member_is_noted(monkeypatch):
    head = gzip_bytes(BTF)

    class Stuck:
        eof = False
        unused_data = b""
        unconsumed_tail = b""
        calls = 0

        def decompress(self, data, max_length):
            self.unconsumed_tail = data
            return b""

    real = archive.zlib.decompressobj
    made = []

    def factory(wbits):
        made.append(wbits)
        return real(wbits) if len(made) == 1 else Stuck()

    monkeypatch.setattr(archive.zlib, "decompressobj", factory)
    notes = []
    assert archive.decompress_gzip(head + gzip_bytes(b"x"), LIMIT, notes=notes) == BTF
    assert len(notes) == 1 and "gzip member 2" in notes[0] and "makes no progress" in notes[0]


def lzma_bytes(data: bytes, *, preset: int) -> bytes:
    import lzma
    return lzma.compress(data, format=lzma.FORMAT_XZ, preset=preset)


ZSTD_FRAME = b"\x28\xb5\x2f\xfd" + bytes(32)


def test_zstd_data_is_recognised_and_refused_with_a_way_out():
    assert archive.container_kind(ZSTD_FRAME) == "zstd"
    with pytest.raises(ParseError, match="zstd-compressed data .* zstd -d"):
        archive.unpack(ZSTD_FRAME, LIMIT)
    with pytest.raises(ParseError, match="no BTF or ELF data inside the tar container; kvm.ko.zst: zstd-compressed"):
        archive.unpack(tar_bytes([("kvm.ko.zst", ZSTD_FRAME)]), LIMIT)
    notes = []
    found = archive.unpack(tar_bytes([("kvm.ko.zst", ZSTD_FRAME), ("a.btf", BTF)]), LIMIT, notes=notes)
    assert found == [("a.btf", BTF)] and notes == [f"kvm.ko.zst: {archive.ZSTD_UNSUPPORTED}"]
    notes = []
    with pytest.raises(ParseError, match="the data: zstd-compressed"):
        archive.unpack(gzip_bytes(ZSTD_FRAME), LIMIT, notes=notes)


def test_decompressed_streams_that_are_neither_btf_nor_elf_are_kept_for_a_search():
    image = b"MZ" + bytes(0x100) + BTF + bytes(0x40)
    with pytest.raises(ParseError, match="no BTF or ELF data inside the gzip container"):
        archive.unpack(gzip_bytes(image), LIMIT)  # unpack itself is unchanged
    assert archive.decompressed_streams(gzip_bytes(image), LIMIT) == [("", image)]
    streams = archive.decompressed_streams(tar_bytes([("Image.gz", gzip_bytes(image)), ("notes.txt", b"text")]), LIMIT)
    assert streams == [("Image", image)]  # a tar member that was not decompressed is not kept
    assert archive.decompressed_streams(tar_bytes([("notes.txt", b"text")]), LIMIT) == []
    assert archive.decompressed_streams(image, LIMIT) == [] and archive.decompressed_streams(BTF, LIMIT) == []
    found = archive.decompressed_streams(tar_bytes([("Image.xz", xz_bytes(image)), ("b.btf", BTF)]), LIMIT)
    assert found == [("Image", image)]
    members = [(f"Image{n}.gz", gzip_bytes(image + bytes([n]))) for n in range(archive.MAX_RAW_PAYLOADS + 2)]
    notes = []
    streams = archive.decompressed_streams(tar_bytes(members), 1 << 24, notes=notes)
    assert [name for name, _data in streams] == [f"Image{n}" for n in range(archive.MAX_RAW_PAYLOADS)]
    assert len(notes) == 2 and all("was not searched for BTF" in note for note in notes)
    with pytest.raises(LimitError):
        archive.decompressed_streams(gzip_bytes(image), 16)


def test_decompressed_streams_turn_memory_errors_into_limit_errors(monkeypatch):
    def boom(*_args, **_kwargs):
        raise MemoryError
    monkeypatch.setattr(archive, "_unpack", boom)
    with pytest.raises(LimitError, match="not enough memory"):
        archive.decompressed_streams(gzip_bytes(BTF), LIMIT)


def test_only_data_with_a_btf_magic_value_is_kept_for_a_search_and_the_largest_win():
    image = b"MZ" + bytes(0x100) + BTF + bytes(0x40)
    docs = [(f"doc{n}.gz", gzip_bytes(b"changelog %d\n" % n * 30)) for n in range(archive.MAX_RAW_PAYLOADS + 2)]
    notes = []
    streams = archive.decompressed_streams(tar_bytes(docs + [("boot/Image.gz", gzip_bytes(image))]), LIMIT,
                                           notes=notes)
    assert streams == [("boot/Image", image)] and notes == []
    # A plain tar member is kept as well (tar, tar.gz and tar.xz).
    plain = tar_bytes([("boot/Image", image), ("notes.txt", b"text")])
    for wrapped in (plain, gzip_bytes(plain), xz_bytes(plain)):
        assert archive.decompressed_streams(wrapped, LIMIT) == [("boot/Image", image)]
    # Over the cap, the largest are kept wherever they are, and the others are named.
    sized = [(f"s{n}.gz", gzip_bytes(image + bytes(n))) for n in range(archive.MAX_RAW_PAYLOADS + 2)]
    notes = []
    streams = archive.decompressed_streams(tar_bytes(sized), LIMIT, notes=notes)
    assert sorted(name for name, _data in streams) == [f"s{n}" for n in range(2, archive.MAX_RAW_PAYLOADS + 2)]
    assert [note.split(" was")[0] for note in notes] == ["decompressed data s0", "decompressed data s1"]
    assert all("largest" in note for note in notes)
    assert archive._has_btf_magic(bytes(archive._IN_CHUNK - 2) + BTF[:4])  # across a chunk boundary
    assert not archive._has_btf_magic(bytes(archive._IN_CHUNK + 10))
