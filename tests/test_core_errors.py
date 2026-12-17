from __future__ import annotations

import pytest

from btf_import.core.errors import AnalysisCancelled, BtfImportError, LimitError, ParseError


def test_the_hierarchy():
    assert issubclass(ParseError, BtfImportError) and issubclass(BtfImportError, Exception)
    assert issubclass(LimitError, ParseError)
    assert issubclass(AnalysisCancelled, BtfImportError) and not issubclass(AnalysisCancelled, ParseError)


def test_parse_error_carries_its_offset():
    error = ParseError("bad header", 0x20)
    assert error.offset == 0x20 and error.message == "bad header" and str(error) == "bad header (at 0x20)"
    plain = LimitError("too many types")
    assert plain.offset is None and str(plain) == "too many types"
    with pytest.raises(ParseError):
        raise LimitError("caught as a ParseError")
