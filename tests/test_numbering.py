"""Mutation-label resolution, including the two bugs that actually bit us."""

import pytest

from abopt.numbering import NumberingError, align_offset, parse_label


def test_parses_plain_label():
    p = parse_label("H:D98W")
    assert (p.chain, p.wt, p.number, p.insertion, p.mut) == ("H", "D", 98, "", "W")


def test_parses_insertion_code():
    p = parse_label("H:Y100aA")
    assert (p.number, p.insertion, p.mut) == (100, "a", "A")


def test_insertion_code_is_upper_cased_for_pdb_lookup():
    """AB-Bind writes `100a`; PDB files write `100A`.

    A case-sensitive lookup silently drops every inserted residue, and
    insertions are concentrated in CDR-H3 -- so the rows lost are the most
    important ones. This is a regression test for a real bug.
    """
    assert parse_label("H:Y100aA").key == (100, "A")
    assert parse_label("H:Y100AA").key == (100, "A")


def test_rejects_malformed_label():
    for bad in ("H-D98W", "D98W", "H:98W", "H:D98", ""):
        with pytest.raises(NumberingError):
            parse_label(bad)


def test_negative_residue_numbers_parse():
    """Some depositors number leader residues negatively."""
    assert parse_label("A:M-2L").number == -2


def test_align_offset_exact_substring():
    assert align_offset("AAABBBCCC", "BBB") == 3


def test_align_offset_handles_leading_gap():
    reference = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    observed = reference[5:]
    assert align_offset(reference, observed) == 5


def test_align_offset_returns_none_when_unrelated():
    assert align_offset("A" * 60, "W" * 60) is None


def test_align_offset_empty():
    assert align_offset("ABC", "") is None
