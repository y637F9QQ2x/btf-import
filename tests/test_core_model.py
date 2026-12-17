from __future__ import annotations

import dataclasses

import pytest

from btf_import.core import model
from btf_import.core.btf import parse
from btf_import.core.model import Btf, BtfType, Header, KindStats, Member

from btfgen import SPEC_LAYOUT, BtfBuilder, kernel_corpus, split_corpus

#: (kind, name, info_sz, elem_sz) from the BTF documentation of the Linux 7.4 release candidates.
SPEC = (
    (0, "UNKN", 0, 0), (1, "INT", 4, 0), (2, "PTR", 0, 0), (3, "ARRAY", 12, 0), (4, "STRUCT", 0, 12),
    (5, "UNION", 0, 12), (6, "ENUM", 0, 8), (7, "FWD", 0, 0), (8, "TYPEDEF", 0, 0), (9, "VOLATILE", 0, 0),
    (10, "CONST", 0, 0), (11, "RESTRICT", 0, 0), (12, "FUNC", 0, 0), (13, "FUNC_PROTO", 0, 8), (14, "VAR", 4, 0),
    (15, "DATASEC", 0, 12), (16, "FLOAT", 0, 0), (17, "DECL_TAG", 4, 0), (18, "TYPE_TAG", 0, 0),
    (19, "ENUM64", 0, 12), (20, "LOC_PARAM", 4, 4), (21, "LOC_PROTO", 0, 4), (22, "LOCSEC", 0, 12),
)


def test_known_layout_matches_the_specification():
    assert model.NR_KINDS == len(SPEC) == len(model.KNOWN_LAYOUT) == len(model.KIND_NAMES) == len(SPEC_LAYOUT)
    for kind, name, info_sz, elem_sz in SPEC:
        assert model.KIND_NAMES[kind] == name
        assert model.KNOWN_LAYOUT[kind] == (info_sz, elem_sz) == SPEC_LAYOUT[kind]
        assert getattr(model, f"KIND_{name}") == kind


def test_masks_and_caps():
    assert model.KIND_MASK == 0x7F and model.VLEN_MASK == 0xFFFFFF and model.KIND_SHIFT == 24
    assert (model.INT_SIGNED, model.INT_CHAR, model.INT_BOOL) == (1, 2, 4)
    assert (model.LINKAGE_STATIC, model.LINKAGE_GLOBAL, model.LINKAGE_EXTERN) == (0, 1, 2)
    assert model.MAX_BLOB == model.MAX_DECOMPRESSED == 256 << 20 and model.MAX_TYPES == 0xFFFFF
    assert (model.MAX_NAME, model.MAX_DEPTH, model.MAX_CANDIDATES, model.MAX_TAR_MEMBERS) == (1024, 64, 64, 4096)


@pytest.mark.parametrize("cls", [Header, Member, BtfType, KindStats, model.Param, model.EnumValue, model.SecInfo])
def test_records_are_frozen_with_slots(cls):
    assert dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen
    assert "__slots__" in cls.__dict__


def test_btf_lookup_and_counts():
    corpus = kernel_corpus()
    btf = parse(corpus.data)
    assert btf.first_id == 1 and btf.last_id == btf.count == len(btf.types) and not btf.split
    assert btf.get(0) is None and btf.get(-1) is None and btf.get(btf.last_id + 1) is None and btf.get("1") is None
    assert btf.get(corpus.ids["task_struct"]).name == "task_struct"
    assert btf.get(corpus.ids["task_struct"]).kind_name == "STRUCT"
    with pytest.raises(dataclasses.FrozenInstanceError):
        btf.first_id = 2  # type: ignore[misc]
    module = split_corpus(corpus)
    split = parse(module.data, base=btf)
    assert split.split and split.first_id == btf.last_id + 1
    assert split.get(corpus.ids["int"]).name == "int" and split.get(module.ids["kvm"]).name == "kvm"
    assert [t.id for t in split.all_types()] == list(range(1, split.last_id + 1))
    assert split.stats.total == split.count and btf.stats.count(99) == 0


def test_kind_names_of_unknown_kinds():
    assert BtfType(1, 40, "x", False, 0).kind_name == "KIND_40"


def test_btf_with_no_types():
    empty = parse(BtfBuilder().build())
    assert isinstance(empty, Btf) and empty.count == 0 and empty.last_id == 0 and empty.all_types() == ()


def test_distilled_bases_and_the_provisional_kinds():
    btf = parse(kernel_corpus().data)
    assert btf.distilled is False and dataclasses.replace(btf, distilled=True).distilled
    assert model.PROVISIONAL_KINDS == frozenset((20, 21, 22)) and model.MAX_ELEMENTS == 1 << 22
