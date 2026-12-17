"""In-memory BTF, ELF and archive writers for the tests (every fixture is generated here, nothing is bundled).

The encoder follows the public BTF documentation independently of the plugin's
reader (its kind table is written out again below), so a reader bug cannot
hide behind a shared constant.
"""

from __future__ import annotations

import gzip
import io
import lzma
import random
import struct
import tarfile
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# Kinds and (info_sz, elem_sz) per kind, re-stated from the specification for the writer.
INT, PTR, ARRAY, STRUCT, UNION, ENUM, FWD, TYPEDEF, VOLATILE, CONST, RESTRICT = range(1, 12)
FUNC, FUNC_PROTO, VAR, DATASEC, FLOAT, DECL_TAG, TYPE_TAG, ENUM64 = range(12, 20)
LOC_PARAM, LOC_PROTO, LOCSEC = 20, 21, 22
SPEC_LAYOUT = ((0, 0), (4, 0), (0, 0), (12, 0), (0, 12), (0, 12), (0, 8), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
               (0, 0), (0, 8), (4, 0), (0, 12), (0, 0), (4, 0), (0, 0), (0, 12), (4, 4), (0, 4), (0, 12))
SIGNED, CHAR, BOOL = 1, 2, 4
STATIC, GLOBAL, EXTERN = 0, 1, 2


class BtfBuilder:
    """Appends BTF type records; :meth:`build` writes the blob (a split blob when ``base`` is given)."""

    def __init__(self, *, big_endian: bool = False, base: Optional["BtfBuilder"] = None) -> None:
        self.big_endian = big_endian
        self.base = base
        self.first_id = base.next_id if base is not None else 1
        self.str_base = base.str_total if base is not None else 0
        self.strings = bytearray() if base is not None else bytearray(b"\x00")
        self._offsets: Dict[str, int] = {"": 0}
        self.records: List[bytes] = []
        self.e = ">" if big_endian else "<"

    @property
    def next_id(self) -> int:
        return self.first_id + len(self.records)

    @property
    def str_total(self) -> int:
        return self.str_base + len(self.strings)

    def s(self, text: str) -> int:
        """The offset of ``text`` (shared with the base, as pahole deduplicates strings against it)."""
        if self.base is not None and text in self.base._offsets:
            return self.base._offsets[text]
        if text not in self._offsets:
            self._offsets[text] = self.str_total
            self.strings += text.encode("utf-8") + b"\x00"
        return self._offsets[text]

    def u32(self, *values: int) -> bytes:
        return b"".join(struct.pack(self.e + "I", v & 0xFFFFFFFF) for v in values)

    def raw(self, name: str, kind: int, vlen: int, kflag: bool, size_type: int, tail: bytes = b"") -> int:
        info = (int(kflag) << 31) | ((kind & 0x7F) << 24) | (vlen & 0xFFFFFF)
        self.records.append(self.u32(self.s(name) if isinstance(name, str) else name, info, size_type) + tail)
        return self.next_id - 1

    # -- kinds
    def int_(self, name: str, size: int, encoding: int = 0, bits: Optional[int] = None, offset: int = 0) -> int:
        bits = size * 8 if bits is None else bits
        return self.raw(name, INT, 0, False, size, self.u32((encoding << 24) | (offset << 16) | bits))

    def ptr(self, target: int) -> int:
        return self.raw("", PTR, 0, False, target)

    def array(self, elem: int, nelems: int, index: int = 0) -> int:
        return self.raw("", ARRAY, 0, False, 0, self.u32(elem, index, nelems))

    def struct(self, name: str, size: int, members: Sequence[tuple], kflag: Optional[bool] = None,
               union: bool = False) -> int:
        """``members`` are ``(name, type, bit_offset[, bitfield_size])``."""
        rows = [(m[0], m[1], m[2], m[3] if len(m) > 3 else 0) for m in members]
        if kflag is None:
            kflag = any(r[3] for r in rows)
        tail = b"".join(self.u32(self.s(n), t, (bits << 24 | off) if kflag else off) for n, t, off, bits in rows)
        return self.raw(name, UNION if union else STRUCT, len(rows), kflag, size, tail)

    def union(self, name: str, size: int, members: Sequence[tuple], kflag: Optional[bool] = None) -> int:
        return self.struct(name, size, members, kflag, union=True)

    def enum(self, name: str, size: int, values: Sequence[Tuple[str, int]], signed: bool = False) -> int:
        tail = b"".join(self.u32(self.s(n), v) for n, v in values)
        return self.raw(name, ENUM, len(values), signed, size, tail)

    def enum64(self, name: str, size: int, values: Sequence[Tuple[str, int]], signed: bool = False) -> int:
        tail = b"".join(self.u32(self.s(n), v & 0xFFFFFFFF, (v >> 32) & 0xFFFFFFFF) for n, v in values)
        return self.raw(name, ENUM64, len(values), signed, size, tail)

    def fwd(self, name: str, union: bool = False) -> int:
        return self.raw(name, FWD, 0, union, 0)

    def typedef(self, name: str, target: int) -> int:
        return self.raw(name, TYPEDEF, 0, False, target)

    def volatile(self, target: int) -> int:
        return self.raw("", VOLATILE, 0, False, target)

    def const(self, target: int) -> int:
        return self.raw("", CONST, 0, False, target)

    def restrict(self, target: int) -> int:
        return self.raw("", RESTRICT, 0, False, target)

    def type_tag(self, name: str, target: int) -> int:
        return self.raw(name, TYPE_TAG, 0, False, target)

    def func_proto(self, ret: int, params: Sequence[Tuple[str, int]], varargs: bool = False) -> int:
        rows = list(params) + ([("", 0)] if varargs else [])
        return self.raw("", FUNC_PROTO, len(rows), False, ret, b"".join(self.u32(self.s(n), t) for n, t in rows))

    def func(self, name: str, proto: int, linkage: int = GLOBAL) -> int:
        return self.raw(name, FUNC, linkage, False, proto)

    def var(self, name: str, type_id: int, linkage: int = GLOBAL) -> int:
        return self.raw(name, VAR, 0, False, type_id, self.u32(linkage))

    def datasec(self, name: str, size: int, entries: Sequence[Tuple[int, int, int]]) -> int:
        return self.raw(name, DATASEC, len(entries), False, size, b"".join(self.u32(*e) for e in entries))

    def float_(self, name: str, size: int) -> int:
        return self.raw(name, FLOAT, 0, False, size)

    def decl_tag(self, name: str, target: int, component_idx: int = -1) -> int:
        return self.raw(name, DECL_TAG, 0, False, target, self.u32(component_idx))

    def loc_param(self, size: int, flags: int, values: Sequence[int]) -> int:
        return self.raw("", LOC_PARAM, len(values), False, size, self.u32(flags, *values))

    def loc_proto(self, params: Sequence[int]) -> int:
        return self.raw("", LOC_PROTO, len(params), False, 0, self.u32(*params))

    def locsec(self, name: str, sites: Sequence[Tuple[int, int, int]]) -> int:
        return self.raw(name, LOCSEC, len(sites), False, 0, b"".join(self.u32(*site) for site in sites))

    def unknown(self, kind: int, vlen: int, payload: bytes, name: str = "") -> int:
        return self.raw(name, kind, vlen, False, 0, payload)

    # -- output
    def build(self, *, layout: bool = False, extra_layout: Optional[Dict[int, Tuple[int, int]]] = None,
              hdr_len: Optional[int] = None, header_padding: bytes = b"") -> bytes:
        types = b"".join(self.records)
        strings = bytes(self.strings)
        entries = b""
        if layout or extra_layout:
            table = list(SPEC_LAYOUT)
            for kind, sizes in sorted((extra_layout or {}).items()):
                while len(table) <= kind:
                    table.append((0, 0))
                table[kind] = sizes
            entries = b"".join(bytes([i, e]) + struct.pack(self.e + "H", 0) for i, e in table)
        size = hdr_len if hdr_len is not None else (32 if entries else 24)
        str_off = len(types)
        pad = (-(str_off + len(strings))) % 4 if entries else 0
        layout_off = str_off + len(strings) + pad if entries else 0
        head = struct.pack(self.e + "HBBIIIII", 0xEB9F, 1, 0, size, 0, len(types), str_off, len(strings))
        if size >= 32:
            head += self.u32(layout_off, len(entries))
        head = (head + header_padding).ljust(size, b"\x00")[:size]
        return head + types + strings + bytes(pad) + entries


# --------------------------------------------------------------------------- the kernel-like corpus


@dataclass
class Corpus:
    data: bytes
    ids: Dict[str, int] = field(default_factory=dict)
    builder: Optional[BtfBuilder] = None


def kernel_corpus(ptr: int = 8, *, big_endian: bool = False, layout: bool = True) -> Corpus:
    """A small BTF with the shapes a kernel's BTF has (bitfields, anonymous members, per-CPU variables...)."""
    b = BtfBuilder(big_endian=big_endian)
    i: Dict[str, int] = {}
    i["char"] = b.int_("char", 1, SIGNED | CHAR)
    i["uchar"] = b.int_("unsigned char", 1)
    i["short"] = b.int_("short int", 2, SIGNED)
    i["ushort"] = b.int_("short unsigned int", 2)
    i["int"] = b.int_("int", 4, SIGNED)
    i["uint"] = b.int_("unsigned int", 4)
    i["long"] = b.int_("long int", ptr, SIGNED)
    i["ulong"] = b.int_("long unsigned int", ptr)
    i["llong"] = b.int_("long long int", 8, SIGNED)
    i["ullong"] = b.int_("long long unsigned int", 8)
    i["bool"] = b.int_("_Bool", 1, BOOL)
    i["u8"] = b.typedef("u8", i["uchar"])
    i["u16"] = b.typedef("u16", i["ushort"])
    i["u32"] = b.typedef("u32", i["uint"])
    i["u64"] = b.typedef("u64", i["ullong"])
    i["bool_t"] = b.typedef("bool", i["bool"])
    i["uint8_t"] = b.typedef("uint8_t", i["u8"])
    i["size_t"] = b.typedef("size_t", i["ulong"])
    i["ptr_lh"] = b.ptr(b.next_id + 1)
    i["list_head"] = b.struct("list_head", 2 * ptr, [("next", i["ptr_lh"], 0), ("prev", i["ptr_lh"], 8 * ptr)])
    i["page_flags"] = b.struct("page_flags", 8, [("a", i["uint"], 0, 3), ("b", i["uint"], 3, 5),
                                                 ("c", i["uint"], 35, 3), ("d", i["u8"], 40, 0)])
    i["int4"] = b.int_("unsigned int", 4, 0, bits=4)
    i["int6"] = b.int_("unsigned int", 4, 0, bits=6, offset=2)
    i["legacy_bits"] = b.struct("legacy_bits", 4, [("x", i["int4"], 0), ("y", i["int6"], 4)], kflag=False)
    i["u_val"] = b.union("u_val", 8, [("i", i["int"], 0), ("l", i["llong"], 0)])
    i["anon_xy"] = b.struct("", 8, [("x", i["int"], 0), ("y", i["int"], 32)])
    i["outer"] = b.struct("outer", 16, [("", i["anon_xy"], 0), ("z", i["ullong"], 64)])
    i["anon_atomic"] = b.struct("", 4, [("counter", i["int"], 0)])
    i["atomic_t"] = b.typedef("atomic_t", i["anon_atomic"])
    i["pid_type"] = b.enum("pid_type", 4, [("PIDTYPE_PID", 0), ("PIDTYPE_TGID", 1), ("PIDTYPE_MAX", 4)])
    i["signed_e"] = b.enum("signed_e", 4, [("NEG", -1), ("POS", 1)], signed=True)
    i["big_flags"] = b.enum64("big_flags", 8, [("BIG_A", 1 << 40), ("BIG_NEG", -2)], signed=True)
    i["anon_enum"] = b.enum("", 4, [("TASK_COMM_LEN", 16)])
    i["opaque"] = b.fwd("opaque")
    i["ptr_opaque"] = b.ptr(i["opaque"])
    i["const_char"] = b.const(i["char"])
    i["pcc"] = b.ptr(i["const_char"])
    i["cb_proto"] = b.func_proto(i["int"], [("arg", i["ptr_opaque"])])
    i["ptr_cb"] = b.ptr(i["cb_proto"])
    i["vlong"] = b.volatile(i["long"])
    i["comm"] = b.array(i["char"], 16, i["int"])
    i["flex"] = b.array(i["int"], 0, i["int"])
    i["user_tag"] = b.type_tag("user", i["char"])
    i["ptr_user"] = b.ptr(i["user_tag"])
    i["restrict_p"] = b.restrict(i["pcc"])
    i["task_struct"] = b.struct("task_struct", 72 if ptr == 8 else 44, [
        ("state", i["vlong"], 0), ("comm", i["comm"], 8 * ptr), ("tasks", i["list_head"], 8 * (ptr + 16)),
        ("mm", i["ptr_opaque"], 8 * (3 * ptr + 16)), ("fn", i["ptr_cb"], 8 * (4 * ptr + 16)),
        ("ubuf", i["ptr_user"], 8 * (5 * ptr + 16)), ("pid", i["int"], 8 * (6 * ptr + 16)),
        ("flex", i["flex"], 8 * (6 * ptr + 20))])
    i["pkt"] = b.struct("pkt", 7, [("a", i["u8"], 0), ("b", i["u32"], 8), ("c", i["ushort"], 40)])
    i["foo"] = b.struct("foo", 4, [("v", i["int"], 0)])
    i["foo_enum"] = b.enum("foo", 4, [("FOO_A", 0)])
    i["foo_typedef"] = b.typedef("foo", i["foo"])
    i["list_head_dup"] = b.struct("list_head", 4, [("only", i["int"], 0)])
    i["ptr_task"] = b.ptr(i["task_struct"])
    i["sched_proto"] = b.func_proto(0, [("prev", i["ptr_task"])])
    i["schedule_tail"] = b.func("schedule_tail", i["sched_proto"], GLOBAL)
    i["printk_proto"] = b.func_proto(i["int"], [("fmt", i["pcc"])], varargs=True)
    i["printk"] = b.func("_printk", i["printk_proto"], GLOBAL)
    i["static_proto"] = b.func_proto(i["long"], [("a", i["int"]), ("b", i["u64"])])
    i["static_fn"] = b.func("do_static", i["static_proto"], STATIC)
    i["dup1"] = b.func("dup_fn", i["sched_proto"], STATIC)
    i["dup2"] = b.func("dup_fn", i["static_proto"], STATIC)
    i["same1"] = b.func("same_fn", i["static_proto"], STATIC)
    i["same2"] = b.func("same_fn", i["static_proto"], STATIC)
    i["bad_func"] = b.func("bad_fn", i["int"], GLOBAL)
    i["isra"] = b.func("do_static.isra.0", i["static_proto"], STATIC)
    i["runqueues"] = b.var("runqueues", i["list_head"], GLOBAL)
    i["cpu_number"] = b.var("cpu_number", i["int"], GLOBAL)
    i["percpu"] = b.datasec(".data..percpu", 0x100, [(i["cpu_number"], 0x0, 4),
                                                     (i["runqueues"], 0x40, 2 * ptr)])
    i["jiffies"] = b.var("jiffies_64", i["u64"], GLOBAL)
    i["ext"] = b.var("CONFIG_X", i["int"], EXTERN)
    i["outside"] = b.var("outside_var", i["int"], GLOBAL)
    i["data"] = b.datasec(".data", 0x20, [(i["jiffies"], 0x10, 8), (i["ext"], 0, 4), (i["outside"], 0x1E, 4)])
    i["dbl"] = b.float_("double", 8)
    i["noinline"] = b.decl_tag("noinline", i["static_fn"], -1)
    i["lp"] = b.loc_param(8, 1, [0x10, 0x20])
    i["lproto"] = b.loc_proto([i["lp"]])
    i["locsec"] = b.locsec("inline.text", [(i["static_fn"], i["lproto"], 0x1234), (i["static_fn"], i["lproto"], 8)])
    return Corpus(b.build(layout=layout), i, b)


def split_corpus(base: Corpus) -> Corpus:
    """A module's split BTF on top of :func:`kernel_corpus` (shares its strings, refers to its types)."""
    k = BtfBuilder(base=base.builder, big_endian=base.builder.big_endian)
    i: Dict[str, int] = {}
    int_id = base.ids["int"]
    # list_head is two pointers (16 bytes in the 64-bit corpus), so vcpus sits at byte 16
    i["kvm"] = k.struct("kvm", 24, [("tasks", base.ids["list_head"], 0), ("vcpus", int_id, 128)])
    i["ptr_kvm"] = k.ptr(i["kvm"])
    i["proto"] = k.func_proto(int_id, [("kvm", i["ptr_kvm"])])
    i["kvm_init"] = k.func("kvm_init", i["proto"], GLOBAL)
    i["kvm_debug"] = k.var("kvm_debug", int_id, GLOBAL)
    i["bss"] = k.datasec(".bss", 8, [(i["kvm_debug"], 4, 4)])
    i["vmx_e"] = k.enum("vmx_mode", 4, [("VMX_ON", 1)])
    return Corpus(k.build(), i, k)


def distilled_corpus(kernel: Corpus, ptr: int = 8) -> Tuple[Corpus, Corpus]:
    """``(distilled base, module)``: a module whose ``.BTF.base`` keeps only what it uses of :func:`kernel_corpus`.

    As upstream ``Documentation/bpf/btf.rst`` describes ``.BTF.base``: named
    structs, unions and enums with their size and no members (vlen 0), plus
    the integers, floats and forward declarations, under the kernel's names.
    """
    d = BtfBuilder(big_endian=kernel.builder.big_endian)
    ids: Dict[str, int] = {}
    ids["int"] = d.int_("int", 4, SIGNED)
    ids["long"] = d.int_("long int", ptr, SIGNED)
    ids["list_head"] = d.struct("list_head", 2 * ptr, [])
    ids["pid_type"] = d.enum("pid_type", 4, [])
    ids["opaque"] = d.fwd("opaque")
    ids["double"] = d.float_("double", 8)
    m = BtfBuilder(base=d, big_endian=kernel.builder.big_endian)
    mi: Dict[str, int] = {}
    mi["kvm"] = m.struct("kvm", 48, [("tasks", ids["list_head"], 0), ("vcpus", ids["int"], 128),
                                     ("o", m.ptr(ids["opaque"]), 192), ("t", ids["pid_type"], 256),
                                     ("d", ids["double"], 320)])
    mi["ptr_kvm"] = m.ptr(mi["kvm"])
    mi["proto"] = m.func_proto(ids["int"], [("kvm", mi["ptr_kvm"])])
    mi["kvm_init"] = m.func("kvm_init", mi["proto"], GLOBAL)
    return Corpus(d.build(), ids, d), Corpus(m.build(), mi, m)


# --------------------------------------------------------------------------- ELF


SHF_ALLOC = 0x2
SHF_COMPRESSED = 0x800
SHT_PROGBITS = 1
SHT_NOBITS = 8


def elf_file(sections: Sequence[tuple], *, wide: bool = True, big_endian: bool = False,
             compress: Sequence[str] = (), zstd: Sequence[str] = (), xindex: bool = False) -> bytes:
    """An ELF file with ``sections`` (``(name, data[, sh_type[, flags[, addr]]])``) and a section-name table."""
    e = ">" if big_endian else "<"
    ehsize, shentsize = (64, 64) if wide else (52, 40)
    names = bytearray(b"\x00")
    rows = []
    blob = bytearray(ehsize)
    for entry in sections:
        name, data = entry[0], entry[1]
        sh_type = entry[2] if len(entry) > 2 else SHT_PROGBITS
        flags = entry[3] if len(entry) > 3 else 0
        addr = entry[4] if len(entry) > 4 else 0
        if name in compress or name in zstd:
            payload = zlib.compress(data) if name in compress else b"\x28\xb5\x2f\xfd" + data
            ch_type = 1 if name in compress else 2
            chdr = struct.pack(e + "IIQQ", ch_type, 0, len(data), 1) if wide else \
                struct.pack(e + "III", ch_type, len(data), 1)
            data = chdr + payload
            flags |= SHF_COMPRESSED
        name_off = len(names)
        names += name.encode() + b"\x00"
        while len(blob) % 8:
            blob.append(0)
        offset = len(blob)
        if sh_type != SHT_NOBITS:
            blob += data
        rows.append((name_off, sh_type, flags, addr, offset, len(data)))
    shstr_name = len(names)
    names += b".shstrtab\x00"
    rows.append((shstr_name, 3, 0, 0, len(blob), len(names)))
    blob += names
    while len(blob) % 8:
        blob.append(0)
    shoff = len(blob)
    count = len(rows) + 1
    shstrndx = count - 1

    def header(row) -> bytes:
        name, sh_type, flags, addr, offset, size = row[:6]
        link = row[6] if len(row) > 6 else 0
        if wide:
            return struct.pack(e + "IIQQQQIIQQ", name, sh_type, flags, addr, offset, size, link, 0, 1, 0)
        return struct.pack(e + "IIIIIIIIII", name, sh_type, flags, addr, offset, size, link, 0, 1, 0)

    null = (0, 0, 0, 0, 0, count if xindex else 0, shstrndx if xindex else 0)
    blob += header(null) + b"".join(header(row) for row in rows)
    ident = b"\x7fELF" + bytes([2 if wide else 1, 2 if big_endian else 1, 1, 0]) + bytes(8)
    e_shnum = 0 if xindex else count
    e_shstrndx = 0xFFFF if xindex else shstrndx
    if wide:
        rest = struct.pack(e + "HHIQQQIHHHHHH", 1, 62, 1, 0, 0, shoff, 0, ehsize, 0, 0, shentsize, e_shnum,
                           e_shstrndx)
    else:
        rest = struct.pack(e + "HHIIIIIHHHHHH", 1, 3, 1, 0, 0, shoff, 0, ehsize, 0, 0, shentsize, e_shnum,
                           e_shstrndx)
    blob[:ehsize] = ident + rest
    return bytes(blob)


# --------------------------------------------------------------------------- containers and memory images


def xz_bytes(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_XZ)


def gzip_bytes(data: bytes) -> bytes:
    return gzip.compress(data, mtime=0)


def tar_bytes(members: Sequence[Tuple[str, bytes]], *, fmt: int = tarfile.GNU_FORMAT) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=fmt) as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            archive.addfile(info, io.BytesIO(data))
    return out.getvalue()


def memory_image(blobs: Sequence[Tuple[int, bytes]], size: int, *, seed: int = 1, fake_headers: int = 4) -> bytes:
    """``size`` bytes of noise with ``blobs`` placed at their offsets and a few fake BTF magic values."""
    rng = random.Random(seed)
    image = bytearray(rng.randbytes(size))
    for _index in range(fake_headers):
        at = rng.randrange(0, size - 8)
        image[at:at + 4] = rng.choice((b"\x9f\xeb\x01\x00", b"\xeb\x9f\x01\x00"))
    for offset, blob in blobs:
        image[offset:offset + len(blob)] = blob
    return bytes(image)
