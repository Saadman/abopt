"""CDR annotation must reproduce published boundaries exactly.

These are regression tests against ground truth, not smoke tests. The CDR
boundaries of trastuzumab are published and fixed; if this file fails, every
downstream table in the pipeline is addressing the wrong residues, and it will
do so silently while continuing to produce plausible numbers.
"""

import pytest

from abopt.anatomy import AnnotationError, annotate_chain

# Trastuzumab (Herceptin) variable domains. PDB 1N8Z chains H and L.
TRASTUZUMAB_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
    "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
TRASTUZUMAB_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSR"
    "SGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)

# Published Kabat CDRs.
EXPECTED_H = {
    "CDR-H1": "DTYIH",
    "CDR-H2": "RIYPTNGYTRYADSVKG",
    "CDR-H3": "WGGDGFYAMDY",
}
EXPECTED_L = {
    "CDR-L1": "RASQDVNTAVA",
    "CDR-L2": "SASFLYS",
    "CDR-L3": "QQHYTTPPT",
}

# Pembrolizumab, as a second scaffold with a different CDR-H3 length, so the
# anchors are not accidentally tuned to one molecule.
PEMBROLIZUMAB_VH = (
    "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKN"
    "RVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS"
)
PEMBROLIZUMAB_VL = (
    "EIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARF"
    "SGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK"
)


def test_heavy_chain_cdrs_match_published():
    anatomy = annotate_chain(TRASTUZUMAB_VH, "H")
    found = {
        name: region.sequence(anatomy.sequence)
        for name, region in anatomy.cdrs.items()
    }
    assert found == EXPECTED_H


def test_light_chain_cdrs_match_published():
    anatomy = annotate_chain(TRASTUZUMAB_VL, "L")
    found = {
        name: region.sequence(anatomy.sequence)
        for name, region in anatomy.cdrs.items()
    }
    assert found == EXPECTED_L


def test_second_scaffold_annotates_sanely():
    """A different antibody, with a 12-residue CDR-H3 instead of 11."""
    heavy = annotate_chain(PEMBROLIZUMAB_VH, "H")
    light = annotate_chain(PEMBROLIZUMAB_VL, "L")

    h3 = heavy.cdrs["CDR-H3"].sequence(heavy.sequence)
    assert h3 == "RDYRFDMGFDY"
    # CDR-H1 is always exactly five residues in Kabat.
    assert heavy.cdrs["CDR-H1"].length == 5
    # CDR-L2 is always exactly seven.
    assert light.cdrs["CDR-L2"].length == 7
    assert light.cdrs["CDR-L3"].sequence(light.sequence) == "QHSRDLPLT"


def test_all_six_loops_are_found():
    heavy = annotate_chain(TRASTUZUMAB_VH, "H")
    light = annotate_chain(TRASTUZUMAB_VL, "L")
    assert set(heavy.cdrs) == {"CDR-H1", "CDR-H2", "CDR-H3"}
    assert set(light.cdrs) == {"CDR-L1", "CDR-L2", "CDR-L3"}


def test_regions_do_not_overlap_and_are_ordered():
    for seq, chain in ((TRASTUZUMAB_VH, "H"), (TRASTUZUMAB_VL, "L")):
        anatomy = annotate_chain(seq, chain)
        spans = sorted((r.start, r.end) for r in anatomy.cdrs.values())
        for (_, end), (start, _) in zip(spans, spans[1:]):
            assert end <= start, "CDR regions must not overlap"
        assert spans[0][0] > 0, "a CDR cannot start at the N-terminus"
        assert spans[-1][1] < len(seq), "a CDR cannot run to the C-terminus"


def test_region_of_classifies_framework_and_loops():
    anatomy = annotate_chain(TRASTUZUMAB_VH, "H")
    assert anatomy.region_of(0) == "FR"
    h3 = anatomy.cdrs["CDR-H3"]
    assert anatomy.region_of(h3.start) == "CDR-H3"
    assert anatomy.region_of(h3.end) == "FR"


def test_cdr_positions_count():
    heavy = annotate_chain(TRASTUZUMAB_VH, "H")
    light = annotate_chain(TRASTUZUMAB_VL, "L")
    # 5 + 17 + 11 heavy, 11 + 7 + 9 light
    assert len(heavy.cdr_positions()) == 33
    assert len(light.cdr_positions()) == 27


def test_rejects_non_amino_acids():
    with pytest.raises(AnnotationError, match="non-amino-acid"):
        annotate_chain(TRASTUZUMAB_VH.replace("EVQ", "EXQ"), "H")


def test_rejects_too_short():
    """Passing a CDR instead of a domain should fail loudly, not guess."""
    with pytest.raises(AnnotationError, match="variable domain"):
        annotate_chain("WGGDGFYAMDY", "H")


def test_rejects_missing_framework_motif():
    """A domain with the FR4 motif destroyed cannot be annotated."""
    broken = TRASTUZUMAB_VH.replace("WGQGTLVTVSS", "AAAAAAAAAAA")
    with pytest.raises(AnnotationError):
        annotate_chain(broken, "H")
