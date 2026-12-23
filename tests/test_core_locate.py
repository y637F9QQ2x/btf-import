from __future__ import annotations

import pytest

from btf_import.core import locate
from btf_import.core.btf import parse
from btf_import.core.errors import AnalysisCancelled, LimitError, ParseError
from btf_import.core.plan import Named, build_plan

from btfgen import (SIGNED, BtfBuilder, distilled_corpus, elf_file, gzip_bytes, kernel_corpus, memory_image,
                    split_corpus, tar_bytes, xz_bytes)

KERNEL = kernel_corpus()
MODULE = split_corpus(KERNEL)


def small_blob() -> bytes:
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.ptr(1)
    return b.build()


def carve(image: bytes, base: int = 0x10000, *, window: int = 4096, **caps):
    """Feed ``image`` to a Carver in overlapping windows, as the view adapter does."""
    def read_at(address, length):
        offset = address - base
        return image[max(0, offset):max(0, offset) + length] if offset >= 0 else b""
    carver = locate.Carver(read_at, **caps)
    end = base + len(image)
    pos = base
    while pos < end and not carver.limited:
        length = min(window, end - pos)
        carver.feed(image[pos - base:pos - base + length], pos, end)
        if pos + length >= end:
            break
        pos += length - locate.OVERLAP
    return carver


def test_scan_window_finds_both_byte_orders():
    data = b"xx\x9f\xeb\x01\x00yy\xeb\x9f\x01\x00" + b"\x9f\xeb\x01"
    assert locate.scan_window(data, 0x100) == (0x102, 0x108)
    assert locate.scan_window(b"", 0) == () and locate.OVERLAP == 3 and locate.WINDOW == 4 << 20


def test_carving_a_memory_image_with_several_blobs():
    image = memory_image([(0x1000, small_blob()), (0x3000, KERNEL.data), (0x6000, MODULE.data)], 0x8000)
    carver = carve(image)
    found = {c.address: c for c in carver.candidates}
    assert set(found) == {0x11000, 0x13000, 0x16000}
    assert found[0x16000].split and not found[0x13000].split and found[0x13000].types == KERNEL.builder.next_id - 1
    best = locate.choose(carver.candidates)
    assert best.address == 0x13000 and best.size == len(KERNEL.data) and "BTF at 0x13000" in best.label
    assert carver.parses == 3 and carver.warnings == []


def test_a_blob_across_a_window_boundary():
    image = bytes(4090) + KERNEL.data + bytes(100)  # the header straddles the first window's end
    carver = carve(image)
    assert [c.address for c in carver.candidates] == [0x10000 + 4090]
    image = bytes(4094) + KERNEL.data  # only the first two magic bytes are in the first window
    assert [c.address for c in carve(image).candidates] == [0x10000 + 4094]


def test_blobs_running_past_their_region_and_fake_headers_are_rejected():
    truncated = bytes(64) + KERNEL.data[:-10]
    assert carve(truncated).candidates == []
    fake = b"\x9f\xeb\x01\x00" + bytes(60) + b"\xeb\x9f\x01\x00\xff\xff\xff\xff" + bytes(64)
    carver = carve(fake)
    assert carver.candidates == [] and carver.parses == 0 and carver.probes == 2
    corrupt = bytearray(KERNEL.data)
    corrupt[36:40] = b"\xff\xff\xff\xff"  # the first record's info word (after the 32-byte header): kind 127
    carver = carve(bytes(16) + bytes(corrupt))
    assert carver.candidates == [] and carver.parses == 1


def test_the_candidate_and_probe_caps():
    image = memory_image([(n * 0x200, small_blob()) for n in range(6)], 0x1000, fake_headers=0)
    carver = carve(image, max_candidates=3)
    assert len(carver.candidates) == 3 and carver.limited and "more than 3 BTF header candidates" in carver.warnings[0]
    flood = b"\x9f\xeb\x01\x00" * 64
    carver = carve(flood, max_probes=10)
    assert carver.limited and "more than 10 BTF magic values" in carver.warnings[0]


def test_hits_inside_a_found_blob_are_not_parsed_again():
    nested = bytearray(KERNEL.data)
    carver = carve(bytes(nested) + bytes(8))
    assert len(carver.candidates) == 1 and carver.parses == 1


def test_validate_and_choose_edges():
    blob = small_blob()
    read = lambda address, length: (bytes(8) + blob)[address:address + length]  # noqa: E731
    assert locate.validate(read, 8, 8 + len(blob)).size == len(blob)
    assert locate.validate(read, 8, 8 + 10) is None and locate.validate(read, 0, 8 + len(blob)) is None
    assert locate.validate(lambda a, n: b"", 0, 100) is None
    short = lambda address, length: (bytes(8) + blob)[address:address + min(length, 40)]  # noqa: E731
    assert locate.validate(short, 8, 8 + len(blob)) is None
    with pytest.raises(AnalysisCancelled):
        big = BtfBuilder()
        for _ in range(5000):
            big.int_("int", 4, SIGNED)
        data = big.build()
        locate.validate(lambda a, n: data[a:a + n], 0, len(data), lambda: True)
    split = locate.Candidate(0, 999, True, 5)
    assert locate.choose([split]) is None and locate.choose([]) is None


def test_from_elf_with_and_without_a_distilled_base():
    plain = elf_file([(".BTF", KERNEL.data)])
    found = locate.from_elf(lambda o, n: plain[o:o + n], len(plain))
    assert found.main == KERNEL.data and found.base is None and found.origin == "ELF section .BTF"
    module = elf_file([(".BTF", MODULE.data), (".BTF.base", KERNEL.data)])
    found = locate.from_elf(lambda o, n: module[o:o + n], len(module), origin="kvm.ko")
    assert found.base == KERNEL.data and "with its distilled base .BTF.base" in found.origin
    none = elf_file([(".text", b"\x90")])
    with pytest.raises(ParseError, match="no .BTF section"):
        locate.from_elf(lambda o, n: none[o:o + n], len(none))


def test_from_bytes_for_every_container():
    assert locate.from_bytes(KERNEL.data).origin == "raw BTF data"
    assert locate.from_bytes(elf_file([(".BTF", KERNEL.data)])).main == KERNEL.data
    for wrapped in (xz_bytes(KERNEL.data), gzip_bytes(KERNEL.data), tar_bytes([("a.btf", KERNEL.data)]),
                    xz_bytes(tar_bytes([("5.15.0.btf", KERNEL.data)]))):
        assert locate.from_bytes(wrapped).main == KERNEL.data
    elf_member = locate.from_bytes(tar_bytes([("vmlinux", elf_file([(".BTF", KERNEL.data)]))]))
    assert elf_member.main == KERNEL.data and elf_member.origin == "tar member vmlinux: section .BTF"
    with pytest.raises(ParseError, match="not BTF, ELF"):
        locate.from_bytes(b"nothing here")


def test_from_bytes_prefers_btf_names_then_whole_blobs_then_size():
    archive = tar_bytes([("kvm.btf", MODULE.data), ("tiny.btf", small_blob()), ("vmlinux.btf", KERNEL.data),
                         ("other", KERNEL.data + bytes(4))])
    found = locate.from_bytes(archive)
    assert found.main == KERNEL.data and found.origin == "tar member vmlinux.btf"
    assert [c.label for c in found.candidates] == ["tiny.btf", "kvm.btf", "other"]
    assert [c.split for c in found.candidates] == [False, True, False]


def test_from_bytes_reports_unusable_archives():
    broken = tar_bytes([("vmlinux", elf_file([(".text", b"\x90")]))])
    with pytest.raises(ParseError, match="no usable BTF in the archive: vmlinux: the ELF file has no .BTF section"):
        locate.from_bytes(broken)
    junk = tar_bytes([("x.btf", b"\x9f\xeb\x01\x00" + bytes(4))])
    with pytest.raises(ParseError, match="no usable BTF"):
        locate.from_bytes(junk)


def test_from_bytes_keeps_every_problem_and_note_of_an_archive_it_could_use(monkeypatch):
    no_btf = elf_file([(".text", b"\x90")])
    archive_data = tar_bytes([("vmlinux.btf", KERNEL.data), ("broken", no_btf), ("also_broken", no_btf)])
    found = locate.from_bytes(archive_data)
    assert found.main == KERNEL.data and found.candidates == ()
    assert found.warnings == ("tar member broken: the ELF file has no .BTF section (not used)",
                              "tar member also_broken: the ELF file has no .BTF section (not used)")
    assert locate.from_bytes(tar_bytes([("a.btf", KERNEL.data)])).warnings == ()
    many = tar_bytes([(f"m{n}", no_btf) for n in range(6)])
    with pytest.raises(ParseError, match="; and 2 more$"):
        locate.from_bytes(many)
    joined = xz_bytes(tar_bytes([("a.btf", KERNEL.data)])) + xz_bytes(b"x")[:-12]
    assert any(w.startswith("xz stream 2 at offset") for w in locate.from_bytes(joined).warnings)
    monkeypatch.setattr(locate, "unpack", lambda raw, budget, notes: notes.extend(f"n{i}" for i in range(6)) or [])
    with pytest.raises(ParseError, match="no usable BTF in the archive; n0; n1; n2; n3; and 2 more notes$"):
        locate.from_bytes(many)
    monkeypatch.undo()
    from btf_import.core import archive
    monkeypatch.setattr(archive, "MAX_PAYLOADS", 1)
    capped = locate.from_bytes(tar_bytes([("x", KERNEL.data), ("vmlinux.btf", KERNEL.data), ("y", KERNEL.data)]))
    assert capped.origin == "tar member vmlinux.btf" and capped.warnings[0].startswith("at least 2 archive members")


def test_a_blob_over_a_limit_is_skipped_with_a_warning(monkeypatch):
    from btf_import.core import btf as btf_reader
    image = memory_image([(0x1000, small_blob()), (0x3000, KERNEL.data)], 0x8000)
    monkeypatch.setattr(btf_reader, "MAX_TYPES", 3)
    carver = carve(image)
    assert [c.address for c in carver.candidates] == [0x11000]
    assert len(carver.warnings) == 1 and carver.warnings[0].startswith("BTF at 0x13000 skipped: more than 3 BTF types")
    assert not carver.limited
    said = []
    data = KERNEL.data
    assert locate.validate(lambda a, n: data[a:a + n], 0, len(data), None, said) is None
    assert len(said) == 1 and said[0].startswith("BTF at 0x0 skipped:")
    assert locate.validate(lambda a, n: data[a:a + n], 0, len(data)) is None  # without a list nothing is said
    broken = bytearray(data)
    broken[24:28] = b"\xff\xff\xff\xff"  # a corrupt blob (not a capped one) is dropped without a warning
    assert locate.validate(lambda a, n: bytes(broken[a:a + n]), 0, len(broken), None, said) is None and len(said) == 1


def test_needs_base_and_load():
    assert locate.needs_base(locate.BtfInput(MODULE.data, None, "m"))
    assert not locate.needs_base(locate.BtfInput(MODULE.data, KERNEL.data, "m"))
    assert not locate.needs_base(locate.BtfInput(KERNEL.data, None, "k"))
    assert locate.load(locate.BtfInput(KERNEL.data, None, "k")).count == KERNEL.builder.next_id - 1
    split = locate.load(locate.BtfInput(MODULE.data, None, "m"), KERNEL.data)
    assert split.split and split.base.count == KERNEL.builder.next_id - 1
    own = locate.load(locate.BtfInput(MODULE.data, KERNEL.data, "m"), b"ignored: the input's own base wins")
    assert own.split
    assert not locate.load(locate.BtfInput(KERNEL.data, None, "k"), small_blob()).split  # a base is only for split
    with pytest.raises(ParseError, match="needs the BTF of its kernel as a base"):
        locate.load(locate.BtfInput(MODULE.data, None, "m"))
    with pytest.raises(ParseError, match="itself split BTF"):
        locate.load(locate.BtfInput(MODULE.data, None, "m"), MODULE.data)
    with pytest.raises(ParseError, match="base does not match"):
        locate.load(locate.BtfInput(MODULE.data, None, "m"), small_blob())
    assert parse(KERNEL.data).count == split.base.count


def test_feeding_the_same_window_twice_and_magic_inside_a_blob():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.strings += bytes([0x9F, 0xEB, 0x01, 0x00, 0x00])  # an unused string that looks like a header
    blob = b.build()
    image = bytes(32) + blob + bytes(32)
    carver = carve(image)
    assert len(carver.candidates) == 1 and carver.probes == 1
    carver.feed(image, 0x10000, 0x10000 + len(image))
    assert len(carver.candidates) == 1 and carver.probes == 1
    carver.limited = True
    carver.feed(image, 0x10000, 0x10000 + len(image))
    assert carver.probes == 1


def test_validation_walks_a_candidate_once_and_never_parses_it(monkeypatch):
    blob = KERNEL.data

    def no_parsing(*args, **kwargs):
        raise AssertionError("validate must not parse")

    monkeypatch.setattr(locate.btf_reader, "parse", no_parsing)
    found = locate.validate(lambda address, length: blob[address:address + length], 0, len(blob))
    assert found.types == KERNEL.builder.next_id - 1 and not found.split


def test_elf_members_of_an_archive_share_its_budget():
    elf_kernel = elf_file([(".BTF", KERNEL.data)])
    archive_data = tar_bytes([("a", elf_kernel), ("b", elf_kernel)])
    with pytest.raises(LimitError):
        locate.from_bytes(archive_data, 2 * len(elf_kernel) + len(KERNEL.data) + len(KERNEL.data) // 2)
    assert locate.from_bytes(archive_data, 2 * len(elf_kernel) + 2 * len(KERNEL.data)).main == KERNEL.data
    with pytest.raises(AnalysisCancelled):
        locate.from_bytes(archive_data, 1 << 20, lambda: True)
    assert locate.needs_base(locate.BtfInput(MODULE.data, None, "m"), lambda: False)


def test_a_distilled_base_and_a_base_file():
    base, module = distilled_corpus(KERNEL)
    inp = locate.BtfInput(module.data, base.data, "kvm.ko section .BTF with its distilled base .BTF.base")
    alone = locate.load(inp)
    assert alone.base.distilled and alone.base.count == base.builder.next_id - 1
    notes = []
    relocated = locate.load(inp, KERNEL.data, notes=notes)
    assert not relocated.base.distilled and relocated.base.count == KERNEL.builder.next_id - 1
    assert relocated.first_id == KERNEL.builder.next_id and "relocated onto the base file" in notes[0]
    notes = []
    kept = locate.load(inp, small_blob(), notes=notes)
    assert kept.base.distilled and "could not be used" in notes[0] and "not in it" in notes[0]
    notes = []
    assert locate.load(inp, MODULE.data, notes=notes).base.distilled and "itself split" in notes[0]
    looks = locate.load(locate.BtfInput(module.data, None, "m"), base.data)
    assert looks.base.distilled  # a base file that is a distilled base is recognised by its empty structs
    full = locate.load(locate.BtfInput(MODULE.data, None, "m"), KERNEL.data)
    assert not full.base.distilled


def test_a_module_whose_kernel_changed_a_struct_it_only_points_to_is_relocated():
    """The kernel's task_struct grew since the module was built: libbpf (and this import) still relocate it."""
    full = BtfBuilder()
    full_int = full.int_("int", 4, SIGNED)
    task = full.struct("task_struct", 9152, [("pid", full_int, 0)])
    d = BtfBuilder()
    d_int = d.int_("int", 4, SIGNED)
    shell = d.struct("task_struct", 9088, [])
    m = BtfBuilder(base=d)
    m.func("mod_fn", m.func_proto(d_int, [("p", m.ptr(shell))]))
    notes = []
    moved = locate.load(locate.BtfInput(m.build(), d.build(), "m"), full.build(), notes=notes)
    assert "relocated onto the base file" in notes[0] and moved.get(moved.first_id).ref == task


def test_a_distilled_shell_held_by_value_does_not_make_a_struct_packed():
    """struct sk_entry { u32 family; struct in6_addr addr; } (20 bytes) is 4-aligned, not packed, from .BTF.base."""
    d = BtfBuilder()
    u32 = d.int_("unsigned int", 4)
    d.int_("long int", 8, SIGNED)
    in6 = d.struct("in6_addr", 16, [])
    m = BtfBuilder(base=d)
    m.struct("sk_entry", 20, [("family", u32, 0), ("addr", in6, 32)])
    btf = locate.load(locate.BtfInput(m.build(), d.build(), "m"))
    entry = dict(build_plan(btf, split_only=True).types)["sk_entry"]
    assert (entry.align, entry.packed) == (4, False)
    assert entry.members[1].type == Named("struct", "in6_addr", 16, 4)  # the guess (8), lowered where it sits


def test_carve_searches_bytes_in_overlapping_windows(monkeypatch):
    monkeypatch.setattr(locate, "WINDOW", 64)
    image = b"MZ" + bytes(0x101) + KERNEL.data + bytes(0x33) + small_blob() + bytes(7)
    carver = locate.carve(image)
    assert [(c.address, c.size, c.split) for c in carver.candidates] == [
        (0x103, len(KERNEL.data), False), (0x103 + len(KERNEL.data) + 0x33, len(small_blob()), False)]
    assert locate.carve(b"").candidates == []
    limited = locate.carve(b"\x9f\xeb\x01\x00" * 4, max_probes=1)
    assert limited.limited and "search stopped early" in limited.warnings[0]
    with pytest.raises(AnalysisCancelled):
        locate.carve(image, lambda: True)


def test_from_bytes_searches_a_raw_image_for_btf():
    image = b"MZ" + bytes(0x4FE) + KERNEL.data + bytes(0x100) + small_blob() + bytes(0x300)
    found = locate.from_bytes(image)
    assert found.main == KERNEL.data and found.base is None and found.address is None
    assert found.origin == "BTF found at offset 0x500 of the data by searching it" and found.warnings == ()
    assert [c.label for c in found.candidates] == [
        f"BTF at offset {0x600 + len(KERNEL.data):#x} of the data (2 types)"]
    assert all(c.address is None for c in found.candidates)
    dump = memory_image([(0x2000, KERNEL.data)], 0x4000 + len(KERNEL.data), seed=5)
    assert locate.from_bytes(b"\x00" + dump).main == KERNEL.data


def test_from_bytes_refuses_data_with_only_split_btf_or_none():
    with pytest.raises(ParseError, match="only split BTF of kernel modules was found by searching: split BTF at "
                                         "offset 0x40 of the data"):
        locate.from_bytes(bytes(0x40) + MODULE.data)
    with pytest.raises(ParseError, match="not BTF, ELF, xz, gzip or tar data, and no BTF header was found in it$"):
        locate.from_bytes(bytes(0x40) + b"\x9f\xeb\x01\x00" + bytes(64))


def test_from_bytes_searches_decompressed_images():
    image = b"MZ" + bytes(0x1FE) + KERNEL.data + bytes(0x80)
    found = locate.from_bytes(gzip_bytes(image))
    assert found.main == KERNEL.data and found.origin == "BTF found at offset 0x200 of the decompressed gzip data " \
                                                         "by searching it"
    found = locate.from_bytes(xz_bytes(image))
    assert found.main == KERNEL.data and "of the decompressed xz data" in found.origin
    found = locate.from_bytes(tar_bytes([("boot/Image.gz", gzip_bytes(image)), ("README", b"text")]))
    assert found.main == KERNEL.data and found.origin == "BTF found at offset 0x200 of tar member boot/Image by " \
                                                         "searching it"
    # An ELF member without .BTF is reported as not used when the search finds the BTF elsewhere.
    mixed = tar_bytes([("vmlinux", elf_file([(".text", b"\x90")])), ("Image.gz", gzip_bytes(image))])
    found = locate.from_bytes(mixed)
    assert found.main == KERNEL.data and found.warnings == ("tar member vmlinux: the ELF file has no .BTF section "
                                                            "(not used)",)
    # A usable payload wins: decompressed streams are only searched when nothing else is usable.
    found = locate.from_bytes(tar_bytes([("Image.gz", gzip_bytes(image)), ("a.btf", small_blob())]))
    assert found.main == small_blob() and found.origin == "tar member a.btf"
    with pytest.raises(ParseError, match="^no BTF or ELF data inside the gzip container$"):
        locate.from_bytes(gzip_bytes(b"plain text"))
    # Only split BTF found by searching a container is said, as it is for raw data.
    with pytest.raises(ParseError, match=r"^no BTF or ELF data inside the gzip container; only split BTF of kernel "
                                         r"modules was found by searching: split BTF at offset 0x8 of the "
                                         r"decompressed gzip data \(\d+ types\)$"):
        locate.from_bytes(gzip_bytes(bytes(8) + MODULE.data))
    with pytest.raises(ParseError, match="no usable BTF in the archive: vmlinux: the ELF file has no .BTF section"):
        locate.from_bytes(tar_bytes([("vmlinux", elf_file([(".text", b"\x90")])), ("Image.gz", gzip_bytes(b"x"))]))


def test_from_bytes_refuses_zstd_with_a_way_out():
    with pytest.raises(ParseError, match="zstd -d"):
        locate.from_bytes(b"\x28\xb5\x2f\xfd" + bytes(64))


def test_from_bytes_finds_an_image_after_many_small_compressed_files():
    image = b"MZ" + bytes(0x1FE) + KERNEL.data + bytes(0x80)
    docs = [(f"usr/share/doc/c{n}.gz", gzip_bytes(b"changelog line %d\n" % n * 20)) for n in range(6)]
    found = locate.from_bytes(tar_bytes(docs + [("boot/Image.gz", gzip_bytes(image))]))
    assert found.main == KERNEL.data and found.origin == "BTF found at offset 0x200 of tar member boot/Image by " \
                                                         "searching it"


def test_streams_left_out_of_the_search_are_named_in_the_error(monkeypatch):
    from btf_import.core import archive
    monkeypatch.setattr(archive, "MAX_RAW_PAYLOADS", 1)
    small = gzip_bytes(bytes(8) + MODULE.data)
    large = gzip_bytes(bytes(64) + MODULE.data)
    with pytest.raises(ParseError) as info:
        locate.from_bytes(tar_bytes([("a.gz", small), ("b.gz", large)]))
    text = str(info.value)
    assert text.startswith("no BTF or ELF data inside the tar container; ")
    assert "decompressed data a was not searched for BTF" in text
    assert "split BTF at offset 0x40 of tar member b" in text


def test_from_bytes_searches_a_plain_image_inside_a_tar_archive():
    image = b"MZ" + bytes(0x1FE) + KERNEL.data + bytes(0x80)
    archive_data = tar_bytes([("boot/Image", image), ("README", b"text")])
    for wrapped, kind in ((archive_data, "tar"), (gzip_bytes(archive_data), "gzip"), (xz_bytes(archive_data), "xz")):
        found = locate.from_bytes(wrapped)
        assert found.main == KERNEL.data
        assert found.origin == f"BTF found at offset 0x200 of {kind} member boot/Image by searching it"


def test_whole_btf_in_an_image_wins_over_a_module_without_its_base():
    image = b"MZ" + bytes(0x1FE) + KERNEL.data + bytes(0x80)
    module = elf_file([(".BTF", MODULE.data)])
    found = locate.from_bytes(tar_bytes([("boot/Image.gz", gzip_bytes(image)), ("lib/mod.ko", module)]))
    assert found.main == KERNEL.data and found.base is None and not locate.needs_base(found)
    assert found.origin == "BTF found at offset 0x200 of tar member boot/Image by searching it"
    assert [(c.label, c.split) for c in found.candidates] == [("lib/mod.ko", True)]
    # Without whole BTF anywhere else the module is still what is found.
    alone = locate.from_bytes(tar_bytes([("README.gz", gzip_bytes(b"text")), ("lib/mod.ko", module)]))
    assert alone.main == MODULE.data and alone.origin == "tar member lib/mod.ko: section .BTF"
    # A module with its distilled base is self-contained: no search.
    base, distilled_module = distilled_corpus(KERNEL)
    own = elf_file([(".BTF", distilled_module.data), (".BTF.base", base.data)])
    kept = locate.from_bytes(tar_bytes([("boot/Image.gz", gzip_bytes(image)), ("lib/mod.ko", own)]))
    assert kept.main == distilled_module.data and kept.base == base.data


def test_a_module_without_its_base_says_which_streams_were_not_searched(monkeypatch):
    from btf_import.core import archive
    monkeypatch.setattr(archive, "MAX_RAW_PAYLOADS", 1)
    image = b"MZ" + bytes(0x1FE) + KERNEL.data + bytes(0x80)
    module = elf_file([(".BTF", MODULE.data)])
    decoy = gzip_bytes(b"ZZ" + bytes(0x10) + MODULE.data + bytes(0x4000))
    found = locate.from_bytes(tar_bytes([("lib/mod.ko", module), ("x.gz", decoy),
                                         ("boot/Image.gz", gzip_bytes(image))]))
    # The kernel BTF was left out of the search, so the module stands, and the result says what was left out.
    assert found.main == MODULE.data and found.origin == "tar member lib/mod.ko: section .BTF"
    assert any("decompressed data boot/Image was not searched for BTF" in w for w in found.warnings), found.warnings
    assert not any(w.startswith(locate.SPLIT_ONLY) for w in found.warnings)
    # Nothing left out, nothing added.
    monkeypatch.setattr(archive, "MAX_RAW_PAYLOADS", 4)
    alone = locate.from_bytes(tar_bytes([("README.gz", gzip_bytes(b"text")), ("lib/mod.ko", module)]))
    assert alone.warnings == ()


def test_raw_data_with_only_split_btf_is_not_said_to_have_no_header():
    with pytest.raises(ParseError) as info:
        locate.from_bytes(bytes(0x40) + MODULE.data)
    text = str(info.value)
    assert text.startswith("not BTF, ELF, xz, gzip or tar data; only split BTF of kernel modules was found by "
                           "searching: split BTF at offset 0x40 of the data")
    assert "no BTF header was found" not in text
