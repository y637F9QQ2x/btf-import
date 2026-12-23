# BTF Type Import

Applies the BPF Type Format (BTF) data of a Linux kernel, a kernel module or an
eBPF object to the open Binary Ninja view in one command: the kernel's
structs, unions, enums and typedefs, the prototypes of its functions and the
types of its variables, followed by a Markdown report of what was applied and
what was not.

A kernel built with `CONFIG_DEBUG_INFO_BTF` carries BTF for every type,
function and global variable it was compiled with (in `.BTF` of `vmlinux`,
in `/sys/kernel/btf/vmlinux` at run time, and in `.BTF` of each module).
Binary Ninja 6.0 has DWARF and PDB importers but no BTF importer; the usual
route, `bpftool btf dump file <file> format c` followed by Import Header
File, brings in the types. This plugin reads BTF directly and also applies
the FUNC prototypes and the DATASEC (including per-CPU) variables.

All commands are in the `Plugins > BTF Type Import` menu; the settings are
under `Settings > BTF Type Import` (keys `btf_import.*`); log messages come
from the `BTF Type Import` logger.

## Features

- **Types.** Every named struct, union, enum (ENUM64 included) and typedef is
  defined through the Binary Ninja type API (no C text is parsed), with the
  BTF offsets and sizes. Bitfields keep their exact bit position and width,
  in both BTF encodings (the `kflag` member offsets and the older INT
  offset/bits). Every struct and union is registered with its BTF size and
  its alignment. A struct whose members or size break natural alignment (the
  kernel's `__packed`) is marked packed so its size stays the BTF size; on
  32-bit x86 the i386 ABI alignment of 8-byte scalars (4 bytes) counts as
  natural. A plain `char` keeps the signedness its BTF records (unsigned on
  arm64, and on every architecture since Linux 6.2). Anonymous structs and
  unions are written inline, `typedef struct {...} name` becomes a struct called
  `name`, and anonymous enums are named after their first enumerator
  (`anon_enum_<FIRST>`). Named references carry their width and alignment,
  so members whose type is defined later, or only declared (FWD), keep their
  size.
- **Prototypes.** Every function of the view whose name equals a BTF FUNC
  gets its prototype (variadic functions and void returns included); the
  function's calling convention is kept. A name with several different
  prototypes in the BTF is listed and left alone. When a kernel module is
  imported together with its kernel's BTF, the kernel functions it calls
  (its external and imported function symbols) get the kernel's prototypes
  too.
- **Variables.** The variables of each DATASEC are typed at their address:
  through the view section of the same name and the BTF offset, otherwise
  through a unique data symbol of the same name. A symbol is added where the
  address has none. Variables the view does not map, for example per-CPU
  variables when the view does not map `.data..percpu` at its link address
  (many x86-64 kernels link it at 0), are listed in the report with their
  offset and type.
- **Where the BTF comes from.** In order: the `.BTF` section of the file
  behind the view (read through the raw file, so the non-allocated `.BTF` of
  a `.ko` works too), with the module's distilled base `.BTF.base` when it
  has one; the bytes between the `__start_BTF` and `__stop_BTF` symbols (for
  example after kallsyms naming); a search of the view's bytes for validated
  BTF headers (raw kernel `Image` files and memory dumps). Import BTF from
  File... reads a raw BTF blob (such as a copy of `/sys/kernel/btf/vmlinux`),
  an ELF file (`vmlinux`, `.ko`, eBPF `.o`), and gzip, xz and tar files,
  including BTFHub's `.btf.tar.xz` archives. A file that is none of these
  (a raw arm64 `Image`, a memory dump), and a gzip, xz or tar file that
  holds neither BTF nor ELF (an arm64 `Image.gz`, or an `Image` in a tar
  archive), is searched for validated BTF headers the same way as a view. zstd files (such as `.ko.zst` modules)
  are recognised and refused with a message to decompress them first
  (`zstd -d`): Python 3.10 to 3.13 have no zstd decoder.
- **Kernel modules.** Split BTF continues the type ids and strings of its
  kernel's BTF. A module built out of tree carries a distilled base,
  `.BTF.base`, which keeps the kernel types the module uses with their sizes
  but not their members: those types are referenced by name, with their
  size, and are not defined, so a module import never replaces the full
  kernel types an earlier import defined. With `btf_import.baseFile` set to
  the kernel's BTF, the distilled base is relocated onto it as libbpf
  relocates it when it loads such a module: by kind and name; integers,
  floats and enums also by size, an integer also by encoding; a struct or
  union also by size when the module holds it by value or the kernel has
  more than one struct or union of that name, refused when several of that
  size remain. Where several kernel types match a forward declaration, an
  integer, a float or an enum, one of them is used (a full definition
  first) where libbpf refuses. The kernel
  types the module uses are then defined in full. A module without
  `.BTF.base` uses the file in `btf_import.baseFile` (the UI asks for it
  when that is empty); a base whose strings do not line up with the
  module's references is refused instead of producing wrong types. Only the
  module's own types and the base types they use are defined.
- **The format.** BTF kinds 0 to 22, the 7-bit kind and 24-bit `vlen`
  fields and the layout section added for Linux 7.4 (in the 7.4 release
  candidates), which also lets unknown future kinds be skipped; a changed
  layout entry for one of the new kinds 20 to 22 is followed, with a
  warning. Both byte orders. DECL_TAG, TYPE_TAG (`__user`, `__rcu`,
  `__percpu`), LOC_PARAM, LOC_PROTO and LOCSEC records are counted in the
  report but not applied.
- **Your work is kept.** Types that already exist in the view, and the
  function types and data variables that you, another plugin or debug
  information (DWARF, PDB) set, are left as they are unless
  `btf_import.replaceExisting` is on. What an earlier import defined is
  replaced by the next one, unless it was changed since. A definition with
  no members (a distilled base's size-only struct) never replaces one that
  has members.
- **Hostile input.** Every read is bounds-checked, sizes and counts from the
  file are checked against the bytes present before anything is allocated,
  one archive expands to at most 256 MiB in all (every container level and
  ELF section counted), xz decoding may use at most 128 MiB of memory,
  nesting and the elements of one blob are capped, work on shared or cyclic
  type graphs is memoized and bounded, every long step can be cancelled, and
  a broken type degrades to `void` or raw bytes with a warning instead of
  stopping the import.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`) once it
is listed there, or copy (or clone) this repository into the Binary Ninja
user plugin directory (`Plugins > Open Plugin Folder...`) and restart Binary
Ninja. It needs Binary Ninja build 10601 or later with Python 3 and no other
packages.

## Usage

| Command | What it does |
|---|---|
| Plugins > BTF Type Import > Import BTF from View | Finds the view's BTF (its file's `.BTF`, `__start_BTF`/`__stop_BTF`, or a search of the view) and applies it. |
| Plugins > BTF Type Import > Import BTF from File... | Asks for a file (raw BTF, `vmlinux`, `.ko`, eBPF `.o`, `.gz`, `.xz`, `.tar`, or a raw image that is searched for BTF headers) and applies its BTF to the view. |
| Plugins > BTF Type Import > Show BTF Report (No Changes) | Reads the view's BTF and reports what an import would apply, without changing the view. |

Notes:

- Imports run as a background task with Cancel. All changes of one import
  are a single undo step, and cancelling undoes them.
- For a stripped kernel image, name its functions first (for example with
  kallsyms or vmlinux-to-elf, see Prior art): prototypes and variables are
  matched by name.
- For a kernel module, open the `.ko`. A module with `.BTF.base` imports on
  its own, with the kernel types it uses referenced by name. Set
  `btf_import.baseFile` to the kernel's `vmlinux`, a copy of its
  `/sys/kernel/btf/vmlinux` or a BTFHub archive to have those types defined
  and the kernel functions the module calls typed, and for a module without
  `.BTF.base` (the base must come from the same kernel build).
- The report lists the header, every kind with its count, what was defined,
  kept, renamed and skipped, the names with conflicting prototypes, the
  functions missing from the view (and, separately, those of them the view
  has only as compiler clones such as `.isra.0` or `.cold`, which are not
  typed), the variables that could not be mapped,
  the kernel types referenced by name only and the imported kernel functions
  that were typed.

Settings:

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `btf_import.baseFile` | Base BTF file | (empty) | The kernel BTF a module's split BTF extends. A module without `.BTF.base` needs it (empty: the UI asks for it; headless runs report that it is needed); a module with `.BTF.base` is relocated onto it, so the kernel types it uses are defined in full. |
| `btf_import.searchView` | Search the view for BTF | true | Search the view's bytes for BTF headers when there is no `.BTF` section and no `__start_BTF`/`__stop_BTF`. |
| `btf_import.applyPrototypes` | Apply function prototypes | true | Set the prototype of every function whose name matches a BTF FUNC. |
| `btf_import.typeVariables` | Type variables | true | Type the DATASEC variables the view maps, and name them where no symbol exists. |
| `btf_import.replaceExisting` | Replace existing definitions | false | Also replace the types already in the view (debug information's included) and the function types and data variables that you, another plugin or debug information set. |
| `btf_import.showReport` | Show report | true | Show a Markdown report after an import (Show BTF Report always shows one). |

When names clash in Binary Ninja's single type namespace (C keeps struct,
union and enum tags apart from typedef names), the later type is renamed and
the report lists it: `enum foo` next to `struct foo` becomes `foo__enum`, a
second, different `struct foo` becomes `foo__btf<id>`. `typedef struct foo
foo` is not defined (it would name itself), and typedefs whose names are C
keywords or Binary Ninja's own integer names (`bool`, `uint8_t`, ...) are not
defined; references to them use their target.

### Scripting

An import stores what it defined in the view metadata under
`btf_import.state` (`format` is `btf-import-state` and `version` is `1`;
treat anything else as absent): the source, the type names and the function
and variable addresses it set, each with a CRC-32 fingerprint of the item as
the import left it, and the counts of the report:

```python
state = bv.query_metadata("btf_import.state")
state["source"], len(state["types"]), state["counts"]["prototypes_applied"]
```

The reader and planner in `btf_import.core` work without Binary Ninja:

```python
from btf_import.core import btf, plan

data = open("vmlinux.btf", "rb").read()
parsed = btf.parse(data)
result = plan.build_plan(parsed)
print(parsed.count, len(result.types), len(result.prototypes), len(result.variables))
```

## Limitations

- Prototypes go only to functions whose name equals the BTF name. Compiler
  clones (`.isra`, `.constprop`, `.part`, `.cold`) have other signatures and
  are not typed (the report lists the missing functions the view has only
  as such clones), and functions are never created: the view's analysis or
  a symbol source decides where functions are.
- kallsyms recovery and `__ksymtab` naming are not done here; use kallsyms
  (bn-kallsyms) or vmlinux-to-elf first on stripped images.
- An x86 `bzImage` is not unpacked, and zstd, lz4 or lzo compressed data
  is not decompressed. Open the decompressed image, a `vmlinux`, or the BTF
  itself. A gzip or xz compressed `Image` can be read with Import BTF from
  File.
- Without `btf_import.baseFile`, a module's distilled base (`.BTF.base`)
  gives only the sizes of the kernel types the module uses: they are
  referenced by name and not defined (import the kernel's BTF first, or set
  the base file). Imported kernel functions are typed only when a base file
  is used, since a distilled base has no functions.
- 32-bit x86 kernels are built with `-mregparm=3`, so their functions take
  up to three arguments in registers (EAX, EDX, ECX). Applied prototypes keep each
  function's calling convention, which is the platform default unless you
  changed it: choose a register-argument convention for such functions
  yourself.
- There is no Debug Info parser: the import is a command, because it may
  need to ask for a base file and must be cancellable (and binaryninja-api
  issue #6487 proposes deprecating the Debug Info API).
- DECL_TAG, TYPE_TAG and the inline-site records LOC_PARAM, LOC_PROTO and
  LOCSEC are counted, not applied: Binary Ninja has no model for them.
- On big-endian targets, bitfield bit positions are passed on as BTF stores
  them; this has not been checked against a big-endian kernel.
- eBPF objects that were not yet loaded record no DATASEC offsets; their
  variables are found by symbol name only.
- Whether an earlier import's item was changed since is judged by a
  fingerprint of how it reads back from the view (its class, width and
  members, each member's type by name or as a short summary, a nested
  structure or enumeration by its class, width and number of members; for a
  prototype, its return and parameter types); a change that leaves all of
  these the same is not noticed. Past 4096 nested members in one item, the
  further nested structures and enumerations count by class and width only,
  so checking a type stays cheap however large the types it holds are.
- A distilled base does not record the alignment of the kernel structs it
  keeps. It is taken as at most their size's natural alignment and a
  pointer's, lowered by where the module places them (their offset and the
  size of the struct holding them), so such a member alone never marks a
  struct packed.
- Cross-checking the imported types against DWARF is left as a manual step
  (Binary Ninja's own DWARF import).

## Prior art

Reading BTF and turning it into types for a disassembler is work that others did and shared first, and this plugin builds on what they made public. It is a small, independent helper for Binary Ninja users; the tools below do a great deal that it does not. Many thanks to their authors:

- [btf2ida](https://github.com/nightshift-labs-ai/btf2ida) by Nightshift Labs (MIT license) imports BTF types and function prototypes into IDA Pro, including BTF found in memory images and BTFHub archives.
- [bpftool](https://github.com/libbpf/bpftool) and [libbpf](https://github.com/libbpf/libbpf) by the Linux kernel BPF maintainers (bpftool: GPL-2.0-only OR BSD-2-Clause; libbpf: LGPL-2.1-only OR BSD-2-Clause) are the reference BTF tools. `bpftool btf dump file <file> format c` writes the types as a C header (vmlinux.h) that Binary Ninja can load with Import Header File. This plugin builds the types through the Binary Ninja type API and also applies the FUNC prototypes and DATASEC variables to the view.
- [pahole (dwarves)](https://github.com/acmel/dwarves) by Arnaldo Carvalho de Melo (GPL-2.0) generates the kernel's BTF from DWARF.
- [BTFHub](https://github.com/aquasecurity/btfhub) by Aqua Security (Apache-2.0) publishes BTF files for kernels built without BTF; this plugin reads its `.btf.tar.xz` archives.
- [mquire](https://github.com/trailofbits/mquire) and [btfparse](https://github.com/trailofbits/btfparse) by Trail of Bits (Apache-2.0) read BTF, mquire together with kallsyms from memory dumps.
- [btf2json](https://github.com/vobst/btf2json) by Valentin Obst (MIT license) turns BTF into Volatility 3 symbol files.
- [kallsyms (bn-kallsyms)](https://github.com/zznop/bn-kallsyms) by Brandon Miller (MIT license, per its plugin.json) and [vmlinux-to-elf](https://github.com/marin-m/vmlinux-to-elf) by marin-m (GNU GPL v3) recover the symbol names of kernel images. This plugin matches prototypes and variables by name, so on a stripped image run one of them first.
- The request for Linux kernel types in Binary Ninja, [Vector35/binaryninja-api#5782](https://github.com/Vector35/binaryninja-api/issues/5782), describes the need this plugin addresses.

No code from these projects is used; this implementation follows the public BTF documentation (the Linux kernel's `Documentation/bpf/btf.rst` and `include/uapi/linux/btf.h`). This plugin is not affiliated with or endorsed by any of these projects, their authors, Aqua Security, Trail of Bits, Nightshift Labs or Vector 35.

## Development

The reader and planner in `btf_import/core/` use only the Python standard
library. The tests replace Binary Ninja with a stand-in for its Python API
(`tests/fake_binaryninja`), so no Binary Ninja installation is needed:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

No kernel BTF or other binary data is bundled: `tests/btfgen.py` writes every
fixture in memory (BTF of every kind with and without the layout section,
both byte orders, split BTF, ELF files with plain and compressed sections,
gzip, xz and tar archives, and memory images with BTF inside). Tests that
need something outside the repository are skipped unless an environment
variable turns them on:

| Variable | Effect |
|---|---|
| `BTF_IMPORT_SAMPLES` | A directory: parses and plans every `.btf`, `vmlinux`, `.ko` and `.tar.xz` below it and checks that every named struct's planned members reproduce the BTF bit offsets and sizes and that every bitfield is kept. |
| `BTF_IMPORT_BPFTOOL_RAW` | A directory of `X.btf` files, each next to `X.btf.txt` from `bpftool btf dump file X.btf format raw`: compares every type id (kind, name, size, members, enum values, FUNC linkage, DATASEC entries) with bpftool's dump. |
| `BTF_IMPORT_PERF` | `1`: also asserts CPU-time bounds in the fuzz, hostile-input and fingerprint tests, and (with `BTF_IMPORT_SAMPLES`) parses and plans the largest sample blob under a generous time bound. Any other value, or none, leaves every time bound unchecked. |
| `BN_PYTHON_API` | Binary Ninja's `python` directory: the API conformance test compares the stand-in with its sources (the usual install locations are tried without it). |

## License

Third-party material and credits, with thanks:

- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license), copied
  unmodified as its header invites; its notice is in `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and contains no code
  of Binary Ninja, but it repeats names, signatures and enumeration values of the Binary
  Ninja Python API ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api),
  MIT license, Copyright (c) 2015-2026 Vector 35 Inc); its notice is in
  `tests/fake_binaryninja/PROVENANCE.md`.
- The BTF constants (kind numbers, record layouts, flag bits) are re-stated from the public
  BTF documentation; no text of the kernel's headers is included.

MIT, see [LICENSE](LICENSE).
