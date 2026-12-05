"""Property-based input safety: any input yields a sound Valuation or a typed Unpriceable, never an exception."""

from datetime import date

from conftest import make_tiny_store
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondval.engine import Engine, Unpriceable, Valuation, train_models
from bondval.model.peer import PeerIndex, peer_inputs

_STORE = make_tiny_store()
_PEER = PeerIndex.build(peer_inputs(_STORE))
_GBM, _CQR = train_models(_STORE, _PEER, date(2025, 5, 1), date(2025, 5, 1), date(2025, 6, 1), fast=True)
ENGINE = Engine(_STORE, _PEER, _GBM, _CQR)

isins = st.one_of(st.sampled_from(list(_STORE.bonds.index)), st.text(max_size=14), st.from_regex(r"INE[0-9A-Z]{9}", fullmatch=True))
tickets = st.one_of(st.floats(allow_nan=True, allow_infinity=True), st.floats(min_value=0.01, max_value=5000))


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(isin=isins, as_of=st.one_of(st.dates(date(2019, 1, 1), date(2030, 12, 31)), st.dates()), ticket=tickets)
def test_value_never_raises(isin, as_of, ticket):
    from test_engine import check_invariants

    v = ENGINE.value(isin, as_of, ticket)
    assert isinstance(v, (Valuation, Unpriceable))
    if isinstance(v, Valuation):
        check_invariants(v)
