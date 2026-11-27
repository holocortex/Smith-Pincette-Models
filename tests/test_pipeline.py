import os

import pytest

from smith_pincette import SmithPincette, Span
from smith_pincette._core.decoding import _nms, _weighted_interval_scheduling


def test_interval_scheduling_keeps_best_non_overlapping_set():
    cands = [(0, 10, "a", 0.6), (0, 4, "b", 0.5), (5, 10, "c", 0.5), (12, 15, "d", 0.9)]
    chosen = sorted(_weighted_interval_scheduling(cands, lambda c: c[3]))
    assert chosen == [(0, 4, "b", 0.5), (5, 10, "c", 0.5), (12, 15, "d", 0.9)]


def test_nms_keeps_higher_score_on_overlap():
    assert _nms([(0, 10, "a", 0.6), (5, 12, "b", 0.9), (13, 15, "c", 0.7)], nested=False) == [(5, 12, "b", 0.9), (13, 15, "c", 0.7)]


def test_mask_replaces_spans_in_order():
    sp = SmithPincette.__new__(SmithPincette)
    text = "mail bob@x.org or call 123"
    sp.detect = lambda t, threshold=None, labels=None: [Span(5, 14, "email", 0.9, "bob@x.org"), Span(23, 26, "phone_number", 0.8, "123")]
    assert sp.mask(text) == "mail [EMAIL] or call [PHONE_NUMBER]"
    assert sp.mask(text, placeholder="<{label}>") == "mail <EMAIL> or call <PHONE_NUMBER>"


@pytest.mark.skipif(not os.getenv("SMITH_PINCETTE_MODEL"), reason="set SMITH_PINCETTE_MODEL to a repo id or local model dir")
def test_real_model_finds_email_and_iban():
    model = SmithPincette.from_pretrained(os.environ["SMITH_PINCETTE_MODEL"])
    text = "Please refund Maria Schneider (maria.schneider@example.com), IBAN DE89 3704 0044 0532 0130 00."
    found = {(s.label, s.text) for s in model.detect(text)}
    assert ("email", "maria.schneider@example.com") in found
    assert ("iban", "DE89 3704 0044 0532 0130 00") in found
    assert model.detect("   ") == []


def test_pages_overlaps_keep_only_declared_same_text_pairs():
    from smith_pincette.pages import _resolve
    pairs = {frozenset(("net_total", "taxable_amount"))}
    got = _resolve([(0, 6, "net_total", 0.9), (0, 6, "taxable_amount", 0.8), (0, 6, "gross_total", 0.7), (2, 9, "iban", 0.6)], pairs)
    assert [c[2] for c in got] == ["net_total", "taxable_amount"]


def test_pages_windows_cover_long_text_with_overlap():
    from smith_pincette.pages import SmithPincettePages
    m = SmithPincettePages.__new__(SmithPincettePages)
    m.max_tokens, m.overlap, m.cls_id, m.sep_id = 10, 3, 1, 2
    ids = list(range(100, 120))
    wins = m._windows(ids, [(i, i + 1) for i in range(20)])
    assert all(w[0][0] == 1 and w[0][-1] == 2 and len(w[0]) <= 10 for w in wins)
    assert wins[0][0][1:-1] == ids[:8] and wins[-1][0][-2] == ids[-1] and sorted({t for w in wins for t in w[0][1:-1]}) == ids


@pytest.mark.skipif(not os.getenv("SMITH_PINCETTE_PAGES_MODEL"), reason="set SMITH_PINCETTE_PAGES_MODEL to a repo id or local model dir")
def test_real_pages_model_reads_an_invoice():
    from smith_pincette import SmithPincettePages
    model = SmithPincettePages.from_pretrained(os.environ["SMITH_PINCETTE_PAGES_MODEL"])
    text = ("Muster GmbH, Hauptstr. 1, 10115 Berlin\nRechnung\nRechnungsnummer: RE-2026-0042\nRechnungsdatum: 12.03.2026\n"
            "Nettobetrag: 1.000,00 EUR\nMwSt 19 %: 190,00 EUR\nGesamtbetrag: 1.190,00 EUR\nIBAN: DE89 3704 0044 0532 0130 00")
    r = model.extract(text)
    assert r.doc_type == "invoice"
    assert "RE-2026-0042" in r.values().get("invoice_number", [])
    assert model.extract("   ").doc_type == "other"
