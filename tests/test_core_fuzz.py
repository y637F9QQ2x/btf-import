"""Seeded mutation fuzzing: malformed input only ever raises ParseError (LimitError included), and planning never raises.

Every parser gets at least :data:`ITERATIONS` mutations from ``random.Random(20261216 + k)``: bit flips,
truncation, inflated length fields from per-format field tables, interesting 32-bit values at aligned
offsets, and duplicated or spliced regions.  The container formats also get structure-aware mutations
(xz header fields and gzip header bytes with their CRCs recomputed, tar sizes and type flags with the
header checksum recomputed) so that mutations reach past the checksums, and the planner gets seeded random
type graphs (fan-out, anonymous types, cycles, duplicate names, distilled bases).  Every test runs under a
watchdog that dumps the stacks if it hangs (it does not stop the run).
"""

from __future__ import annotations

import dataclasses
import faulthandler
import os
import random
import struct
import sys
import tarfile
import time
import zlib

import pytest

from btf_import.core import archive, btf as reader, elf, locate
from btf_import.core.errors import ParseError
from btf_import.core.plan import build_plan

from btfgen import (BtfBuilder, elf_file, gzip_bytes, kernel_corpus, memory_image, split_corpus, tar_bytes,
                    xz_bytes)

#: Seconds one fuzz test may run before the watchdog dumps every stack to help find a hang.  It never ends the run
#: and asserts nothing, so a slow runner cannot fail the suite (no time bound runs by default).
WATCHDOG = 600.0


@pytest.fixture(autouse=True)
def _watchdog():
    stream = sys.__stderr__
    if stream is None:  # no console (pythonw): run without the watchdog
        yield
        return
    faulthandler.dump_traceback_later(WATCHDOG, exit=False, file=stream)
    yield
    faulthandler.cancel_dump_traceback_later()

ITERATIONS = 2000
SEED = 20261216
INTERESTING = (0, 1, 0x7F, 0xFF, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFFFF, 1 << 24)
#: CPU seconds the fuzz runs above ``test_the_whole_module_stays_fast`` may take together.
MODULE_BUDGET = 120.0
#: Elapsed-time bounds are machine-dependent and asserted only when BTF_IMPORT_PERF is 1.
PERF = os.environ.get("BTF_IMPORT_PERF", "") == "1"


@pytest.fixture(autouse=True, scope="module")
def _module_clock():
    """This process's CPU time when the module's first test starts (other processes' load cannot skew it)."""
    return time.process_time()


def record_offsets(builder: BtfBuilder, hdr_len: int) -> list:
    offsets, pos = [], hdr_len
    for record in builder.records:
        offsets.append(pos)
        pos += len(record)
    return offsets


def mutate(rng: random.Random, data: bytes, fields=(), endian: str = "<") -> bytes:
    buf = bytearray(data)
    for _round in range(rng.randint(1, 3)):
        if not buf:
            buf += bytes([rng.randrange(256)])
        choice = rng.random()
        if choice < 0.3:  # 1 to 8 bit flips
            for _flip in range(rng.randint(1, 8)):
                buf[rng.randrange(len(buf))] ^= 1 << rng.randrange(8)
        elif choice < 0.42:  # truncation
            del buf[rng.randrange(len(buf)):]
        elif choice < 0.67 and fields:  # an inflated or zeroed length field
            offset, width = rng.choice(fields)
            if offset + width <= len(buf):
                value = rng.choice(INTERESTING + (rng.randrange(1 << (8 * width)),)) & ((1 << (8 * width)) - 1)
                buf[offset:offset + width] = value.to_bytes(width, "big" if endian == ">" else "little")
        elif choice < 0.85 and len(buf) >= 4:  # an interesting value at an aligned offset
            offset = rng.randrange(len(buf) // 4) * 4
            buf[offset:offset + 4] = struct.pack(endian + "I", rng.choice((0, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF)))
        else:  # duplicate or splice a region
            start = rng.randrange(len(buf))
            piece = bytes(buf[start:start + rng.randint(1, 64)])
            at = rng.randrange(len(buf) + 1)
            if rng.random() < 0.5:
                buf[at:at] = piece
            else:
                buf[at:at + len(piece)] = piece
    return bytes(buf)


def btf_fields(corpus, hdr_len: int) -> list:
    fields = [(4, 4), (8, 4), (12, 4), (16, 4), (20, 4)] + ([(24, 4), (28, 4)] if hdr_len >= 32 else [])
    for offset in record_offsets(corpus.builder, hdr_len):
        fields += [(offset, 4), (offset + 4, 4), (offset + 8, 4), (offset + 12, 4)]
    return fields


def plan_safely(parsed) -> None:
    result = build_plan(parsed, ptr_size_hint=8)
    assert not any("internal error" in w for w in result.warnings), result.warnings


def test_btf_parse_standalone():
    rng = random.Random(SEED + 1)
    seeds = []
    for corpus in (kernel_corpus(), kernel_corpus(4, layout=False), kernel_corpus(big_endian=True)):
        hdr_len = 32 if corpus.data[4:8] in (b"\x20\x00\x00\x00", b"\x00\x00\x00\x20") else 24
        seeds.append((corpus.data, btf_fields(corpus, hdr_len), ">" if corpus.builder.big_endian else "<"))
    parsed_count = 0
    for _ in range(ITERATIONS):
        data, fields, endian = rng.choice(seeds)
        mutant = mutate(rng, data, fields, endian)
        try:
            parsed = reader.parse(mutant)
        except ParseError:
            continue
        parsed_count += 1
        plan_safely(parsed)
        reader.infer_pointer_size(parsed)
    assert parsed_count > ITERATIONS // 10


def test_btf_parse_split_with_check_base():
    rng = random.Random(SEED + 2)
    kernel = kernel_corpus()
    base = reader.parse(kernel.data)
    module = split_corpus(kernel)
    fields = btf_fields(module, 24)
    accepted = 0
    for _ in range(ITERATIONS):
        mutant = mutate(rng, module.data, fields)
        try:
            reader.looks_split(mutant)
            reader.check_base(mutant, base)
            parsed = reader.parse(mutant, base=base)
        except ParseError:
            continue
        accepted += 1
        result = build_plan(parsed, split_only=True)
        assert not any("internal error" in w for w in result.warnings)
    assert accepted > ITERATIONS // 20


def elf_fields(data: bytes, wide: bool, endian: str) -> list:
    if wide:
        shoff = struct.unpack_from(endian + "Q", data, 0x28)[0]
        fields = [(0x28, 8), (0x3A, 2), (0x3C, 2), (0x3E, 2)]
        size, offset_field, size_field = 64, 24, 32
    else:
        shoff = struct.unpack_from(endian + "I", data, 0x20)[0]
        fields = [(0x20, 4), (0x2E, 2), (0x30, 2), (0x32, 2)]
        size, offset_field, size_field = 40, 16, 20
    width = 8 if wide else 4
    for index in range(5):
        base = shoff + index * size
        fields += [(base, 4), (base + 4, 4), (base + offset_field, width), (base + size_field, width)]
    return fields


def test_elf_find_sections_and_extract():
    rng = random.Random(SEED + 3)
    btf = kernel_corpus().data
    seeds = []
    for wide in (True, False):
        for big_endian in (False, True):
            for compress in ((), (".BTF",)):
                data = elf_file([(".text", b"\x90" * 16), (".BTF", btf), (".BTF.base", btf[:64])], wide=wide,
                                big_endian=big_endian, compress=compress)
                endian = ">" if big_endian else "<"
                fields = elf_fields(data, wide, endian)
                if compress:
                    ref = elf.find_sections(lambda o, n, d=data: d[o:o + n], len(data))[".BTF"]
                    fields += [(ref.offset, 4), (ref.offset + (8 if wide else 4), 8 if wide else 4)]
                seeds.append((data, fields, endian))
    found = 0
    for _ in range(ITERATIONS):
        data, fields, endian = rng.choice(seeds)
        mutant = mutate(rng, data, fields, endian)
        read = lambda offset, length, m=mutant: m[offset:offset + length]  # noqa: E731
        try:
            sections = elf.find_sections(read, len(mutant))
            for ref in sections.values():
                elf.extract(read, ref, 1 << 20)
        except ParseError:
            continue
        found += 1
    assert found > ITERATIONS // 10


def test_archive_unpack():
    rng = random.Random(SEED + 4)
    btf = kernel_corpus().data
    tarred = tar_bytes([("notes.txt", b"hello"), ("5.4.0.btf", btf)])
    pax = tar_bytes([("dir/" + "n" * 120 + ".btf", btf)], fmt=tarfile.PAX_FORMAT)
    gnu = tar_bytes([("dir/" + "g" * 120 + ".btf", btf)])
    seeds = [
        (xz_bytes(tarred), []), (gzip_bytes(btf) + gzip_bytes(b"x"), [(-4, 4)]), (tarred, [(124, 12), (148, 8)]),
        (pax, [(124, 12), (512 + 124, 12)]), (gnu, [(124, 12), (1024 + 124, 12)]), (xz_bytes(btf), []),
        (gzip_bytes(tar_bytes([("a.btf", btf)])), []),
    ]
    unpacked = 0
    for _ in range(ITERATIONS):
        data, fields = rng.choice(seeds)
        fields = [(len(data) + o if o < 0 else o, w) for o, w in fields]
        mutant = mutate(rng, data, fields)
        try:
            payloads = archive.unpack(mutant, 1 << 20)
        except ParseError:
            continue
        unpacked += 1
        for _name, payload in payloads:
            try:
                locate.from_bytes(payload, 1 << 20)
            except ParseError:
                pass
    assert unpacked > ITERATIONS // 20


def test_locate_scan_and_validate_over_mutated_memory_images():
    rng = random.Random(SEED + 5)
    kernel = kernel_corpus()
    module = split_corpus(kernel)
    image = memory_image([(0x100, kernel.data), (0x1400, module.data)], 0x2000, seed=7)
    fields = [(0x100 + o, w) for o, w in btf_fields(kernel, 32)[:12]] + [(0x1400 + 12, 4), (0x1400 + 20, 4)]
    found_any = 0
    for _ in range(ITERATIONS):
        mutant = mutate(rng, image, fields)

        def read_at(address, length, m=mutant):
            return m[address:address + length] if address >= 0 else b""

        carver = locate.Carver(read_at)
        window = rng.choice((256, 1024, 4096))
        pos = 0
        while pos < len(mutant):
            carver.feed(mutant[pos:pos + window], pos, len(mutant))
            if pos + window >= len(mutant):
                break
            pos += window - locate.OVERLAP
        best = locate.choose(carver.candidates)
        if best is not None:
            found_any += 1
            plan_safely(reader.parse(read_at(best.address, best.size)))
    assert found_any > ITERATIONS // 4


def test_the_whole_module_stays_fast(_module_clock):
    """A CPU-time algorithmic-regression guard for every fuzz run above together, not a benchmark."""
    # CPU time, not wall-clock: a loaded machine slows the run down but cannot make this fail.
    if PERF:
        assert time.process_time() - _module_clock < MODULE_BUDGET


@pytest.mark.parametrize("seed", range(3))
def test_random_bytes_are_refused_cleanly(seed):
    rng = random.Random(SEED + 10 + seed)
    for _ in range(ITERATIONS // 4):
        noise = b"\x9f\xeb\x01\x00" + rng.randbytes(rng.randint(0, 200))
        for call in (reader.parse, reader.looks_split, lambda d: locate.from_bytes(d, 1 << 16),
                     lambda d: locate.load(locate.from_bytes(d, 1 << 16))):
            try:
                call(noise)
            except ParseError:
                pass


# --------------------------------------------------------------------------- one loop per container parser

#: Decompression budgets the container loops pick from: small ones exercise the LimitError paths.
BUDGETS = (1 << 10, 1 << 14, 1 << 20)


def fix_xz(buf: bytearray) -> None:
    """Recompute the stream-header CRC and the first block header's CRC so a header mutation gets past them."""
    if len(buf) >= 12:
        struct.pack_into("<I", buf, 8, zlib.crc32(bytes(buf[6:8])))
    if len(buf) > 12 and buf[12]:
        size = (buf[12] + 1) * 4
        if 12 + size <= len(buf):
            struct.pack_into("<I", buf, 12 + size - 4, zlib.crc32(bytes(buf[12:12 + size - 4])))


#: (offset, width) of the xz fields worth inflating: stream flags, block-header size, block flags, filter id,
#: filter-properties size and the LZMA2 dictionary byte (the field of the memory bomb).
XZ_FIELDS = [(6, 2), (12, 1), (13, 1), (14, 1), (15, 1), (16, 1), (16, 1), (16, 1)]


def mutate_xz(rng: random.Random, data: bytes) -> bytes:
    if rng.random() < 0.5:
        buf = bytearray(data)
        offset, width = rng.choice(XZ_FIELDS)
        value = rng.choice((0, 1, 0x7F, 0xFF, 40, 41, rng.randrange(256), rng.randrange(1 << 16)))
        buf[offset:offset + width] = (value & ((1 << (8 * width)) - 1)).to_bytes(width, "little")
    else:
        buf = bytearray(mutate(rng, data))
    if rng.random() < 0.8:
        fix_xz(buf)
    return bytes(buf)


def test_decompress_xz():
    rng = random.Random(SEED + 20)
    btf = kernel_corpus().data
    seeds = [xz_bytes(btf), xz_bytes(b"first") + xz_bytes(b"second"), xz_bytes(bytes(1 << 15)), xz_bytes(b"")]
    decoded = limited = 0
    for _ in range(ITERATIONS):
        mutant = mutate_xz(rng, rng.choice(seeds))
        try:
            archive.decompress_xz(mutant, rng.choice(BUDGETS))
            decoded += 1
        except ParseError as exc:
            limited += "more than" in str(exc) or "memory" in str(exc)
    assert decoded > ITERATIONS // 20 and limited > 0


def mutate_gzip(rng: random.Random, data: bytes) -> bytes:
    buf = bytearray(data)
    if rng.random() < 0.4 and len(buf) > 10:
        offset, width = rng.choice([(2, 1), (3, 1), (4, 4), (8, 1), (9, 1), (len(buf) - 8, 4), (len(buf) - 4, 4)])
        value = rng.choice(INTERESTING + (rng.randrange(1 << (8 * width)),)) & ((1 << (8 * width)) - 1)
        buf[offset:offset + width] = value.to_bytes(width, "little")
        return bytes(buf)
    return mutate(rng, data)


def test_decompress_gzip():
    rng = random.Random(SEED + 21)
    btf = kernel_corpus().data
    seeds = [gzip_bytes(btf), gzip_bytes(b"one") + gzip_bytes(b"two"), gzip_bytes(bytes(1 << 15)),
             gzip_bytes(b"x") + bytes(16) + gzip_bytes(b"y")]
    decoded = limited = 0
    for _ in range(ITERATIONS):
        mutant = mutate_gzip(rng, rng.choice(seeds))
        try:
            archive.decompress_gzip(mutant, rng.choice(BUDGETS))
            decoded += 1
        except ParseError as exc:
            limited += "more than" in str(exc)
    assert decoded > ITERATIONS // 20 and limited > 0


def _tar_header_offsets(data: bytes) -> list:
    """Offsets of the header blocks of a well-formed tar archive."""
    offsets, pos = [], 0
    while pos + 512 <= len(data) and data[pos:pos + 512].strip(b"\x00"):
        offsets.append(pos)
        size = int(data[pos + 124:pos + 136].replace(b"\x00", b" ").strip() or b"0", 8)
        pos += 512 + (size + 511) // 512 * 512
    return offsets


def mutate_tar(rng: random.Random, data: bytes, headers: list) -> bytes:
    if rng.random() < 0.5 and headers:
        buf = bytearray(data)
        at = rng.choice(headers)
        what = rng.random()
        if what < 0.5:
            size = rng.choice((0, 1, 511, 512, 513, 1 << 20, 1 << 33, rng.randrange(1 << 36)))
            buf[at + 124:at + 136] = (b"%011o\x00" % size)[-12:]
        elif what < 0.75:
            buf[at + 156] = rng.choice(b"0xL57\x00g")
        else:
            buf[at + 124:at + 136] = bytes([0x80]) + rng.randrange(1 << 64).to_bytes(11, "big")
        block = buf[at:at + 512]
        block[148:156] = b" " * 8
        buf[at + 148:at + 156] = (b"%06o\x00 " % sum(block))
        return bytes(buf)
    return mutate(rng, data, [(o + 124, 12) for o in headers] + [(o + 148, 8) for o in headers])


def test_tar_members():
    rng = random.Random(SEED + 22)
    btf = kernel_corpus().data
    seeds = [tar_bytes([("notes.txt", b"hello"), ("5.4.0.btf", btf)]),
             tar_bytes([("dir/" + "n" * 120 + ".btf", btf)], fmt=tarfile.PAX_FORMAT),
             tar_bytes([("dir/" + "g" * 120 + ".btf", btf)]), tar_bytes([(f"f{n}", bytes(n)) for n in range(8)])]
    seeds = [(seed, _tar_header_offsets(seed)) for seed in seeds]
    listed = limited = 0
    for _ in range(ITERATIONS):
        data, headers = rng.choice(seeds)
        try:
            archive.tar_members(mutate_tar(rng, data, headers), rng.choice(BUDGETS), max_members=64)
            listed += 1
        except ParseError as exc:
            limited += "more than" in str(exc) or "larger than" in str(exc)
    assert listed > ITERATIONS // 20 and limited > 0


def _container_seeds(kind: str) -> list:
    kernel = kernel_corpus()
    module = split_corpus(kernel)
    elf_kernel = elf_file([(".BTF", kernel.data)])
    elf_module = elf_file([(".BTF", module.data), (".BTF.base", kernel.data)], compress=(".BTF",))
    if kind == "btf":
        return [kernel.data, kernel_corpus(4, layout=False).data, kernel_corpus(big_endian=True).data]
    if kind == "elf":
        return [elf_kernel, elf_module]
    if kind == "xz":
        return [xz_bytes(tar_bytes([("5.4.0.btf", kernel.data)])), xz_bytes(elf_module)]
    if kind == "gzip":
        return [gzip_bytes(kernel.data), gzip_bytes(tar_bytes([("vmlinux", elf_kernel)]))]
    return [tar_bytes([("kvm.ko", elf_module), ("vmlinux.btf", kernel.data)]),
            tar_bytes([("a.btf.gz", gzip_bytes(kernel.data)), ("b.xz", xz_bytes(module.data))])]


@pytest.mark.parametrize("kind", ["btf", "elf", "xz", "gzip", "tar"])
def test_from_bytes_then_load_for_every_container_kind(kind):
    rng = random.Random(SEED + 23 + len(kind))
    seeds = _container_seeds(kind)
    base = kernel_corpus().data
    loaded = 0
    for _ in range(ITERATIONS):
        data = rng.choice(seeds)
        mutant = {"xz": mutate_xz, "gzip": mutate_gzip}.get(kind, mutate)(rng, data)
        try:
            found = locate.from_bytes(mutant, rng.choice(BUDGETS + (1 << 22,)))
            notes = []
            parsed = locate.load(found, base if rng.random() < 0.5 else None, notes=notes)
        except ParseError:
            continue
        loaded += 1
        if loaded % 8 == 0:
            result = build_plan(parsed, split_only=parsed.base is not None)
            assert not any("internal error" in w for w in result.warnings), result.warnings
    assert loaded > ITERATIONS // 50


def test_from_elf():
    rng = random.Random(SEED + 30)
    kernel = kernel_corpus()
    module = split_corpus(kernel)
    seeds = []
    for wide in (True, False):
        for compress in ((), (".BTF", ".BTF.base")):
            data = elf_file([(".text", b"\x90" * 16), (".BTF", module.data), (".BTF.base", kernel.data)],
                            wide=wide, compress=compress)
            seeds.append((data, elf_fields(data, wide, "<")))
    found = 0
    for _ in range(ITERATIONS):
        data, fields = rng.choice(seeds)
        mutant = mutate(rng, data, fields)
        try:
            locate.from_elf(lambda o, n, m=mutant: m[o:o + n], len(mutant), rng.choice(BUDGETS + (1 << 22,)),
                            budget=archive.Budget(rng.choice(BUDGETS + (1 << 22,))))
        except ParseError:
            continue
        found += 1
    assert found > ITERATIONS // 20


def test_load_main_on_a_mutated_base():
    """``load(main, base)`` with both blobs mutated: a distilled base, a base file, relocation and its failure."""
    rng = random.Random(SEED + 31)
    kernel = kernel_corpus()
    module = split_corpus(kernel)
    base_fields = btf_fields(kernel, 32)
    module_fields = btf_fields(module, 24)
    accepted = 0
    for _ in range(ITERATIONS):
        main = mutate(rng, module.data, module_fields) if rng.random() < 0.6 else module.data
        base = mutate(rng, kernel.data, base_fields) if rng.random() < 0.6 else kernel.data
        distilled = base if rng.random() < 0.5 else None
        base_file = kernel.data if rng.random() < 0.5 else (base if distilled is None else None)
        notes = []
        try:
            parsed = locate.load(locate.BtfInput(main, distilled, "m"), base_file, notes=notes)
        except ParseError:
            continue
        accepted += 1
        result = build_plan(parsed, split_only=parsed.base is not None, extern_names={"_printk", "kvm_init"})
        assert not any("internal error" in w for w in result.warnings), result.warnings
    assert accepted > ITERATIONS // 20


def test_split_checks_on_mutated_blobs():
    rng = random.Random(SEED + 32)
    kernel = kernel_corpus()
    module = split_corpus(kernel)
    fields = btf_fields(module, 24)
    decided = 0
    for _ in range(ITERATIONS):
        mutant = mutate(rng, module.data, fields)
        try:
            split = locate.needs_base(locate.BtfInput(mutant, None, "m"))
            reader.survey(mutant)
        except ParseError:
            continue
        decided += split
    assert decided > ITERATIONS // 20


# --------------------------------------------------------------------------- random type graphs for the planner

NAME_POOL = ("a", "b", "x", "list_head", "int", "foo", "", "", "")


def fan_out(rng: random.Random, builder: BtfBuilder, ref) -> None:
    """Anonymous structs holding the level below several times by value, under several same-named structs."""
    below = ref()
    for _level in range(rng.randint(1, 5)):
        width = rng.randint(1, 8)
        members = [(rng.choice(("m", "n", "")), below if rng.random() < 0.8 else ref(), rng.choice((0, 32)) * k,
                    rng.choice((0, 0, 3))) for k in range(width)]
        below = builder.struct("", rng.choice((4, 8, 64)), members, union=rng.random() < 0.2)
    name = rng.choice(("x", "list_head", "foo"))
    for _copy in range(rng.randint(2, 4)):
        top = [(f"f{k}", below, 0) for k in range(rng.randint(1, 6))]
        if rng.random() < 0.3:
            top.append(("p", builder.ptr(below), 64))
        builder.struct(name, rng.choice((8, 64)), top, union=rng.random() < 0.1)


def random_graph(rng: random.Random, builder: BtfBuilder, count: int, fan: bool = False) -> None:
    """``count`` random records on ``builder``: references may point forward, backward, at themselves or nowhere.

    ``fan`` also writes wide anonymous fan-out under duplicate struct names (:func:`fan_out`) now and then.
    """
    first = builder.next_id

    def ref() -> int:
        roll = rng.random()
        if roll < 0.05:
            return 0
        if roll < 0.08:
            return rng.randrange(1 << 20)
        return rng.randrange(1, first + count + 2)

    def name() -> str:
        return rng.choice(NAME_POOL)

    for _ in range(count):
        if fan and rng.random() < 0.15:
            fan_out(rng, builder, ref)
            continue
        roll = rng.random()
        if roll < 0.18:
            members = []
            shared = ref()
            for index in range(rng.randint(0, 6)):
                target = shared if rng.random() < 0.5 else ref()  # fan-out: the same type more than once
                bits = rng.choice((0, 0, 0, rng.randint(1, 40)))
                members.append((name(), target, rng.choice((0, 8, 32, 64, 3, 96)) * index, bits))
            builder.struct(name(), rng.choice((0, 4, 8, 16, 7, 1 << 20)), members, union=rng.random() < 0.2)
        elif roll < 0.3:
            builder.ptr(ref())
        elif roll < 0.37:
            builder.array(ref(), rng.choice((0, 1, 2, 16, 1 << 20, 0xFFFFFFFF)))
        elif roll < 0.47:
            builder.typedef(name(), ref())
        elif roll < 0.55:
            rng.choice((builder.const, builder.volatile, builder.restrict))(ref())
        elif roll < 0.6:
            builder.type_tag(rng.choice(("user", "rcu")), ref())
        elif roll < 0.68:
            builder.func_proto(ref(), [(name(), ref()) for _p in range(rng.randint(0, 4))], rng.random() < 0.2)
        elif roll < 0.75:
            builder.func(rng.choice(("f", "g", "_printk", "kvm_init", "a.isra.0")), ref(), rng.choice((0, 1, 2)))
        elif roll < 0.82:
            values = [(rng.choice(("A", "B", "")), rng.randrange(-5, 1 << 33)) for _v in range(rng.randint(0, 3))]
            if rng.random() < 0.5:
                builder.enum(name(), rng.choice((1, 2, 4, 3)), [(n, v & 0xFFFFFFFF) for n, v in values])
            else:
                builder.enum64(name(), 8, values, signed=rng.random() < 0.5)
        elif roll < 0.86:
            builder.fwd(name(), union=rng.random() < 0.3)
        elif roll < 0.92:
            var = builder.var(rng.choice(("v", "w", "")), ref(), rng.choice((0, 1, 2)))
            builder.datasec(rng.choice((".data", ".bss")), rng.choice((0, 64)), [(var, rng.randrange(80), 4)])
        elif roll < 0.96:
            builder.int_(rng.choice(("int", "long int", "char", "_Bool")), rng.choice((1, 2, 4, 8, 3)),
                         rng.choice((0, 1, 2, 4)), bits=rng.choice((None, 3, 12)))
        else:
            builder.float_(rng.choice(("double", "float")), rng.choice((4, 8, 16, 3)))


def test_random_type_graphs_plan_quickly_and_without_internal_errors():
    rng = random.Random(SEED + 40)
    slowest = 0.0
    for iteration in range(ITERATIONS):
        base = BtfBuilder()
        base.int_("long int", 8, 1)
        random_graph(rng, base, rng.randint(1, 40))
        data = base.build()
        split = rng.random() < 0.4
        started = time.process_time()
        try:
            parsed = reader.parse(data)
            if split:
                module = BtfBuilder(base=base)
                random_graph(rng, module, rng.randint(1, 30))
                parsed_base = dataclasses.replace(parsed, distilled=rng.random() < 0.5)
                parsed = reader.parse(module.build(), base=parsed_base)
        except ParseError:
            continue
        result = build_plan(parsed, ptr_size_hint=rng.choice((4, 8)), split_only=split,
                            extern_names={"_printk", "f"}, arch_hint=rng.choice(("x86", "x86_64", "")))
        slowest = max(slowest, time.process_time() - started)
        assert not any("internal error" in w for w in result.warnings), (iteration, result.warnings)
    if PERF:
        assert slowest < 5.0, slowest


def test_random_fan_out_under_duplicate_names_plans_without_internal_errors():
    """Same-named structs over shared anonymous fan-out: their comparison keys stay small and planning completes."""
    rng = random.Random(SEED + 41)
    planned = 0
    for iteration in range(ITERATIONS):
        base = BtfBuilder()
        base.int_("long int", 8, 1)
        random_graph(rng, base, rng.randint(1, 30), fan=True)
        split = rng.random() < 0.3
        try:
            parsed = reader.parse(base.build())
            if split:
                module = BtfBuilder(base=base)
                random_graph(rng, module, rng.randint(1, 20), fan=True)
                parsed = reader.parse(module.build(), base=dataclasses.replace(parsed, distilled=rng.random() < 0.5))
        except ParseError:
            continue
        result = build_plan(parsed, ptr_size_hint=8, split_only=split)
        assert not any("internal error" in w for w in result.warnings), (iteration, result.warnings)
        planned += 1
    assert planned > ITERATIONS // 2


def _image_seeds() -> list:
    kernel = kernel_corpus()
    module = split_corpus(kernel)
    image = b"MZ" + bytes(0x1FE) + kernel.data + bytes(0x40) + module.data + bytes(0x20)
    dump = b"\x00" + memory_image([(0x400, kernel.data)], 0x800 + len(kernel.data), seed=7)
    return [image, dump, gzip_bytes(image), xz_bytes(image), tar_bytes([("Image.gz", gzip_bytes(image))]),
            b"\x28\xb5\x2f\xfd" + image]


def test_from_bytes_searching_raw_and_compressed_images():
    """Raw images, Image.gz-like streams and zstd frames: only ParseError, and the searched blob parses."""
    rng = random.Random(SEED + 41)
    seeds = _image_seeds()
    base = kernel_corpus().data
    loaded = 0
    for _ in range(ITERATIONS):
        data = rng.choice(seeds)
        if data[:2] == b"\x1f\x8b":
            mutant = mutate_gzip(rng, data)
        elif data[:6] == b"\xfd7zXZ\x00":
            mutant = mutate_xz(rng, data)
        else:
            mutant = mutate(rng, data)
        try:
            found = locate.from_bytes(mutant, rng.choice(BUDGETS + (1 << 22,)))
            parsed = locate.load(found, base if rng.random() < 0.5 else None)
        except ParseError:
            continue
        loaded += 1
        if loaded % 8 == 0:
            result = build_plan(parsed, split_only=parsed.base is not None)
            assert not any("internal error" in w for w in result.warnings), result.warnings
    assert loaded > ITERATIONS // 50
