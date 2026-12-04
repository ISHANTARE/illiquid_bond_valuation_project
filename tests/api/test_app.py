from datetime import date

import pytest
from fastapi.testclient import TestClient

from bondval.api.app import create_app
from bondval.engine import Engine, train_models
from bondval.model.peer import PeerIndex, peer_inputs


@pytest.fixture(scope="module")
def client(tiny_store):
    peer = PeerIndex.build(peer_inputs(tiny_store))
    gbm, cqr = train_models(tiny_store, peer, date(2025, 5, 1), date(2025, 5, 1), date(2025, 6, 1), fast=True)
    return TestClient(create_app(Engine(tiny_store, peer, gbm, cqr)))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "data_through": "2025-06-30"}


def test_value_happy_path(client):
    r = client.get("/value", params={"isin": "INE001A07011", "as_of": "2025-06-11", "ticket": 5})
    assert r.status_code == 200
    v = r.json()
    assert v["isin"] == "INE001A07011" and v["bucket"] == "retail" and v["as_of"] == "2025-06-11"
    assert v["quantiles"]["price"]["0.05"] <= v["quantiles"]["price"]["0.50"] <= v["quantiles"]["price"]["0.95"]


@pytest.mark.parametrize("params,reason", [
    ({"isin": "INE999Z07999", "as_of": "2025-06-11", "ticket": 5}, "unknown_isin"),
    ({"isin": "INE001A07011", "as_of": "2025-06-11", "ticket": -2}, "invalid_ticket"),
    ({"isin": "INE001A07011", "as_of": "not-a-date", "ticket": 5}, "as_of_out_of_range"),
    ({"isin": "INE001A07011", "as_of": "2025-06-11", "ticket": "abc"}, "invalid_ticket"),
])
def test_unpriceable_is_422_with_reason(client, params, reason):
    r = client.get("/value", params=params)
    assert r.status_code == 422 and r.json() == {"unpriceable": reason}


def test_bond(client):
    r = client.get("/bond/INE001A07011")
    assert r.status_code == 200
    b = r.json()
    assert b["reference"]["coupon_pct"] == 8.0 and 0 < len(b["prints"]) <= 50
    assert client.get("/bond/INE999Z07999").status_code == 404


def test_history_points_in_date_order(client):
    r = client.get("/history/INE001A07011", params={"days": 20, "ticket": 5})
    assert r.status_code == 200
    h = r.json()
    ds = [p["date"] for p in h["valuations"]]
    assert 0 < len(ds) <= 20 and ds == sorted(ds)
    assert all(p["q05"] <= p["q50"] <= p["q95"] for p in h["valuations"])
    assert all(ds[0] <= p["date"] for p in h["prints"])


def test_index_serves_ui(client):
    r = client.get("/")
    assert r.status_code == 200 and 'id="fan"' in r.text
    assert client.get("/static/app.js").status_code == 200
