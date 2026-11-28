"""Developability liability detection, on sequences with known answers."""

from abopt.antibody import Antibody
from abopt import liabilities as lib
from tests.test_anatomy import TRASTUZUMAB_VH, TRASTUZUMAB_VL


def framework_only(chain, index):
    return "FR"


def test_glycosylation_sequon_detected():
    found = lib.scan_chain("AAANASAAA", "H", framework_only)
    glyco = [l for l in found if l.kind == "glycosylation"]
    assert len(glyco) == 1
    assert glyco[0].motif == "NAS"


def test_glycosylation_blocked_by_proline():
    """N-P-S is not a sequon: proline at X blocks the enzyme."""
    found = lib.scan_chain("AAANPSAAA", "H", framework_only)
    assert not [l for l in found if l.kind == "glycosylation"]


def test_deamidation_ng_is_most_severe():
    ng = lib.scan_chain("AANGAA", "H", framework_only)
    nt = lib.scan_chain("AANTAA", "H", framework_only)
    sev_ng = [l.severity for l in ng if l.kind == "deamidation"][0]
    sev_nt = [l.severity for l in nt if l.kind == "deamidation"][0]
    assert sev_ng > sev_nt


def test_isomerisation_and_fragmentation_motifs():
    found = lib.scan_chain("AADGAADPAA", "H", framework_only)
    kinds = {l.kind for l in found}
    assert "isomerisation" in kinds
    assert "fragmentation" in kinds


def test_odd_cysteine_flagged():
    odd = lib.scan_chain("ACAAAAA", "H", framework_only)
    even = lib.scan_chain("ACAACAA", "H", framework_only)
    assert [l for l in odd if l.kind == "free_cysteine"]
    assert not [l for l in even if l.kind == "free_cysteine"]


def test_oxidation_sites():
    found = lib.scan_chain("AAMAAWAA", "H", framework_only)
    ox = sorted(l.motif for l in found if l.kind == "oxidation")
    assert ox == ["M", "W"]


def test_isoelectric_point_ordering():
    """A lysine-rich sequence must have a higher pI than a glutamate-rich one."""
    assert lib.isoelectric_point("KKKKAAAA") > lib.isoelectric_point("EEEEAAAA")


def test_net_charge_sign():
    assert lib.net_charge("KKKK", ph=7.4) > 0
    assert lib.net_charge("DDDD", ph=7.4) < 0


def test_region_weighting_penalises_cdr_hits():
    """The same motif must cost more inside CDR-H3 than in the framework."""
    assert lib.REGION_WEIGHT["CDR-H3"] > lib.REGION_WEIGHT["FR"]


def test_trastuzumab_known_hotspots_are_found():
    """Regression against the published degradation sites of an approved drug.

    The stability literature identifies heavy-chain Asp102 (CDR-H3,
    isomerisation to isoAsp) and light-chain Asn30 (CDR-L1, deamidation) as
    trastuzumab's most susceptible CDR sites. Both are motif-detectable, and
    finding them is the cheapest available check that this module works on a
    real molecule rather than only on synthetic test strings.

    Positions are 0-based sequence indices: H index 101 is sequence position
    102, L index 29 is sequence position 30.
    """
    antibody = Antibody(name="trastuzumab", vh=TRASTUZUMAB_VH, vl=TRASTUZUMAB_VL)
    report = lib.assess(antibody)
    cdr = {(l.chain, l.index, l.kind) for l in report.in_cdrs()}

    assert ("H", 101, "isomerisation") in cdr, "missed Asp102 isomerisation in CDR-H3"
    assert ("L", 29, "deamidation") in cdr, "missed Asn30 deamidation in CDR-L1"


def test_mutation_can_remove_a_liability():
    """Burden must fall when the Asp102-Gly103 motif is broken."""
    antibody = Antibody(name="t", vh=TRASTUZUMAB_VH, vl=TRASTUZUMAB_VL)
    before = lib.assess(antibody).weighted_burden
    # D102G -> E102G removes the Asp-Gly isomerisation motif.
    mutated = TRASTUZUMAB_VH[:101] + "E" + TRASTUZUMAB_VH[102:]
    after = lib.assess(antibody, vh=mutated).weighted_burden
    assert after < before
