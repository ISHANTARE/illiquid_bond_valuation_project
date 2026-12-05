from datetime import date

import numpy as np
import pandas as pd
import pytest

from bondval.data.ratings import RATING_SCALE, RatingBook, issuer_key, notch, parse_grade


@pytest.mark.parametrize(
    "raw,grade",
    [
        ("[ICRA]AA+ (Stable)", "AA+"),
        ("CARE AAA; Stable", "AAA"),
        ("CRISIL AA+/Stable ()", "AA+"),
        ("IND A+/Stable", "A+"),
        ("CrisilAAA", "AAA"),
        ("BWR BBB-", "BBB-"),
        ("CARE PP MLD A-", "A-"),
        ("CRISIL PP-MLD  A+/Stable", "A+"),
        ("A-(CE)#/Stable", "A-"),
        ("IND/A+", "A+"),
        ("Crisil AA+/ Watch Positive", "AA+"),
        ("ACUITE  PP-MLD A", "A"),
        ("CARE BB+; Stable", "BB+"),
        ("ICRA D", "D"),
        ("CARE C", "C"),
        ("AAA", "AAA"),
        ("BWRnBBB-/Negative", "BBB-"),  # literal escape remnants in CF-CRD
        ("CRISIL tAA-", "AA-"),
        ("CARE A1 +", None),
        ("A1+", None),
        ("CRISIL A1+", None),
        ("Withdrawn", None),
        ("CRISIL AA; ICRA Withdrawn", "AA"),
        ("Stable", None),
        ("Reaffirm", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_grade(raw, grade):
    assert parse_grade(raw) == grade


def test_worst_of_multiple_agencies():
    assert parse_grade("CRISIL AAA/Stable;IND AA/Stable ();CARE AA+/Stable ()") == "AA"


def test_notch_scale():
    assert notch("AAA") == 1 and notch("D") == len(RATING_SCALE) == 18 and notch(None) is None


def test_issuer_key():
    assert issuer_key("INE115A07RE1") == "115A"


def _events(rows):
    df = pd.DataFrame(rows, columns=["isin", "agency", "grade", "action", "rating_date"])
    df["issuer_key"] = df["isin"].map(issuer_key)
    df["notch"] = df["grade"].map(notch)
    return df


def _securities(rows):
    df = pd.DataFrame(rows, columns=["isin", "grade"])
    df["issuer_key"] = df["isin"].map(issuer_key)
    return df


EV = _events(
    [
        ("INE001A07011", "CRISIL", "AA", "Reaffirm", date(2025, 1, 5)),
        ("INE001A07011", "ICRA", "AA+", "Reaffirm", date(2025, 3, 1)),
        ("INE001A07011", "CRISIL", "A+", "Downgrade", date(2025, 6, 10)),
        ("INE002B07022", "CARE", "BBB", "New", date(2024, 2, 2)),
    ]
)
SEC = _securities(
    [
        ("INE001A07011", "AAA"),
        ("INE001A07029", None),  # sibling of 001A: issuer-level PIT
        ("INE003C07033", "A"),
        ("INE003C07041", None),  # sibling of 003C: issuer-level snapshot
        ("INE004D07055", None),
    ]
)


def test_pit_uses_only_past_events():
    book = RatingBook(EV, SEC)
    r = book.rating_as_of("INE001A07011", date(2025, 6, 10))
    assert (r.grade, r.source) == ("AA", "pit_bond")  # worst of CRISIL AA, ICRA AA+
    r = book.rating_as_of("INE001A07011", date(2025, 6, 11))
    assert (r.grade, r.source, r.last_action, r.days_since_action) == ("A+", "pit_bond", "Downgrade", 1)


def test_issuer_fallback_then_snapshot_then_unknown():
    book = RatingBook(EV, SEC)
    r = book.rating_as_of("INE001A07029", date(2025, 7, 1))
    assert (r.grade, r.source) == ("A+", "pit_issuer")
    r = book.rating_as_of("INE001A07011", date(2024, 12, 1))  # before any event: snapshot
    assert (r.grade, r.source) == ("AAA", "snapshot_bond")
    r = book.rating_as_of("INE003C07041", date(2025, 7, 1))
    assert (r.grade, r.source) == ("A", "snapshot_issuer")
    r = book.rating_as_of("INE004D07055", date(2025, 7, 1))
    assert (r.grade, r.source, r.notch) == (None, "unknown", None)
    r = book.rating_as_of("INE999Z07999", date(2025, 7, 1))
    assert r.source == "unknown"


def test_vector_equals_scalar():
    book = RatingBook(EV, SEC)
    rng = np.random.default_rng(3)
    isins = list(SEC["isin"]) + ["INE002B07022", "INE002B07030", "INE999Z07999"]
    q = pd.DataFrame(
        {
            "isin": rng.choice(isins, 50),
            "date": [date(2024, 1, 1) + pd.Timedelta(days=int(x)) for x in rng.integers(0, 600, 50)],
        }
    )
    vec = book.ratings_as_of(q)
    for i, row in q.iterrows():
        s = book.rating_as_of(row["isin"], row["date"])
        v = vec.iloc[i]
        assert v["grade"] == s.grade or (pd.isna(v["grade"]) and s.grade is None)
        assert v["rating_source"] == s.source
        assert (pd.isna(v["days_since_action"]) and s.days_since_action is None) or v["days_since_action"] == s.days_since_action
        assert (pd.isna(v["last_action"]) and s.last_action is None) or v["last_action"] == s.last_action


def test_notch_of_missing_values():
    assert notch(pd.NA) is None and notch(float("nan")) is None and parse_grade(pd.NA) is None


def test_book_accepts_string_dtype_grades():
    sec = SEC.copy()
    sec["grade"] = sec["grade"].astype("string")
    assert RatingBook(EV, sec).rating_as_of("INE003C07041", date(2025, 7, 1)).grade == "A"


def test_no_dated_events_falls_back_to_snapshot():
    # CF-CRD files are optional: an empty event list must still give snapshot/unknown ratings (it used to raise MergeError)
    from bondval.data.ratings import load_crd_events

    book = RatingBook(load_crd_events([]), SEC)
    q = pd.DataFrame({"isin": ["INE001A07011", "INE003C07041", "INE004D07055"], "date": [date(2025, 7, 1)] * 3})
    vec = book.ratings_as_of(q)
    assert list(vec["rating_source"]) == ["snapshot_bond", "snapshot_issuer", "unknown"]
    assert list(vec["grade"][:2]) == ["AAA", "A"]
