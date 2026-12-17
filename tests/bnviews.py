"""Fake Binary Ninja views built around generated BTF (as the ELF loader or a raw open would present them)."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import binaryninja as bn

from btfgen import SHF_ALLOC, SHT_PROGBITS, elf_file

TEXT = 0x1000
DATA = 0x3000
KERNEL_FUNCTIONS = (("schedule_tail", TEXT), ("_printk", TEXT + 0x40), ("do_static", TEXT + 0x80),
                    ("same_fn", TEXT + 0xC0), ("dup_fn", TEXT + 0x100), ("do_static.isra.0", TEXT + 0x140))


def elf_view(btf: bytes, *, base: Optional[bytes] = None, functions: Iterable[Tuple[str, int]] = KERNEL_FUNCTIONS,
             ptr: int = 8, filename: str = "/samples/vmlinux", extra_sections: Sequence[tuple] = (),
             big_endian: bool = False, wide: bool = True) -> bn.BinaryView:
    """An ELF view whose raw parent holds ``.BTF`` (and ``.BTF.base``), with a text and a data segment.

    ``.data`` (0x20 bytes) is mapped at :data:`DATA`; ``.data..percpu`` is linked at 0 and not mapped,
    as on many x86-64 kernels.
    """
    sections = [(".text", bytes(0x200), SHT_PROGBITS, SHF_ALLOC, TEXT), (".BTF", btf)]
    if base is not None:
        sections.append((".BTF.base", base))
    sections += list(extra_sections)
    raw = bn.BinaryView(elf_file(sections, wide=wide, big_endian=big_endian), start=0, view_type="Raw",
                        filename=filename)
    image = bytes(0x2400)
    arch = bn.Architecture("x86_64" if ptr == 8 else "x86", ptr,
                           bn.Endianness.BigEndian if big_endian else bn.Endianness.LittleEndian)
    view = bn.BinaryView(image, start=TEXT, arch=arch, view_type="ELF", filename=filename, parent_view=raw,
                         segments=[bn.Segment(TEXT, 0x200), bn.Segment(DATA, 0x100, bn.SegmentFlag.SegmentReadable
                                                                       | bn.SegmentFlag.SegmentWritable)],
                         sections=[bn.Section(".text", TEXT, 0x200), bn.Section(".data", DATA, 0x20),
                                   bn.Section(".bss", DATA + 0x20, 0x20), bn.Section(".data..percpu", 0, 0x100)])
    for name, address in functions:
        view.add_fake_function(address, name)
    return view


def raw_view(data: bytes, *, start: int = 0, filename: str = "/samples/dump.bin", ptr: int = 8,
             segments: Optional[Sequence[bn.Segment]] = None) -> bn.BinaryView:
    """A Raw view of ``data`` (a memory dump or a kernel Image), mapped at ``start``."""
    arch = bn.Architecture("x86_64" if ptr == 8 else "x86", ptr)
    return bn.BinaryView(data, start=start, arch=arch, view_type="Raw", filename=filename, segments=segments)
