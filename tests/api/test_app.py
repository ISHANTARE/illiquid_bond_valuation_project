import json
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


# ---------------------------------------------------------------- the UI's other views
@pytest.fixture()
def tool_client(tiny_store, tmp_path):
    """App rooted in a temporary project folder holding one saved report and one document."""
    peer = PeerIndex.build(peer_inputs(tiny_store))
    gbm, cqr = train_models(tiny_store, peer, date(2025, 5, 1), date(2025, 5, 1), date(2025, 6, 1), fast=True)
    rep = tmp_path / "docs" / "results" / "full"
    rep.mkdir(parents=True)
    (rep / "headline.json").write_text(json.dumps({"cov90": "0.892 [0.890, 0.894]"}), encoding="utf-8")
    (rep / "report.md").write_text("# Report\n", encoding="utf-8")
    (rep / "pit.png").write_bytes(b"\x89PNG")
    (tmp_path / "docs" / "benchmarks.md").write_text("# Benchmarks\n", encoding="utf-8")
    (tmp_path / "secret.md").write_text("no", encoding="utf-8")
    return TestClient(create_app(Engine(tiny_store, peer, gbm, cqr), root=tmp_path)), tmp_path


def test_batch_values_many_and_reports_refusals(client):
    r = client.post("/api/batch", json={"isins": "INE001A07011, INE002B07011\nINE999Z07999", "as_of": "2025-06-11", "ticket": 5})
    assert r.status_code == 200
    b = r.json()
    by = {row["isin"]: row for row in b["rows"]}
    assert b["n"] == 3 and by["INE999Z07999"]["status"] == "unknown_isin"
    ok = by["INE001A07011"]
    assert ok["status"] == "ok" and ok["price_q05"] <= ok["clean_price"] <= ok["price_q95"] and ok["yield"] > 0
    assert client.post("/api/batch", json={"isins": [], "as_of": "2025-06-11"}).status_code == 400
    assert client.post("/api/batch", json={"isins": ["INE001A07011"], "as_of": "bad"}).status_code == 400
    assert client.post("/api/batch", json={"isins": ["INE001A07011"], "as_of": "2025-06-11", "ticket": -1}).status_code == 400


def test_universe_lists_recently_traded_bonds(client):
    u = client.get("/api/universe", params={"days": 30}).json()
    assert "INE001A07011" in u["isins"] and len(u["isins"]) == len(set(u["isins"]))


def test_reports_list_and_files(tool_client):
    c, _ = tool_client
    reps = c.get("/api/reports").json()["reports"]
    assert [r["id"] for r in reps] == ["published"] and reps[0]["headline"]["cov90"].startswith("0.892")
    assert c.get("/api/reports/published/files/report.md").text.strip() == "# Report"
    assert c.get("/api/reports/published/files/pit.png").status_code == 200
    for bad in ("../../secret.md", "..%2F..%2Fsecret.md", "x.exe", "missing.md"):
        assert c.get(f"/api/reports/published/files/{bad}").status_code == 404
    assert c.get("/api/reports/nope/files/report.md").status_code == 404


def test_docs_only_whitelisted(tool_client):
    c, _ = tool_client
    assert c.get("/api/docs/benchmarks").json()["markdown"].strip() == "# Benchmarks"
    assert c.get("/api/docs/verification").status_code == 404  # not present in this folder
    assert c.get("/api/docs/secret").status_code == 404


def test_data_report(client):
    d = client.get("/api/data").json()
    assert d["prints"] > 0 and d["data_through"] == "2025-06-30" and "ok" in d["convention_tiers"]


def test_jobs_validate_and_need_raw_data(tool_client):
    c, _ = tool_client
    assert c.post("/api/jobs/rm-rf", json={}).status_code == 404
    assert c.post("/api/jobs/backtest", json={"mode": "turbo"}).status_code == 400
    assert c.post("/api/jobs/backtest", json={"mode": "fast", "test_start": "yesterday"}).status_code == 400
    assert c.post("/api/jobs/build", json={}).status_code == 412  # no data/raw in this folder
    assert c.post("/api/jobs/verify", json={}).status_code == 412
    assert c.get("/api/jobs/none").status_code == 404


def test_read_only_turns_jobs_and_reload_off(tiny_store, tmp_path):
    peer = PeerIndex.build(peer_inputs(tiny_store))
    gbm, cqr = train_models(tiny_store, peer, date(2025, 5, 1), date(2025, 5, 1), date(2025, 6, 1), fast=True)
    c = TestClient(create_app(Engine(tiny_store, peer, gbm, cqr), root=tmp_path, read_only=True))
    assert c.post("/api/jobs/bench", json={}).status_code == 403 and c.post("/api/reload", json={}).status_code == 403
    assert c.get("/api/info").json()["jobs_enabled"] is False


def test_job_runner_runs_one_job_at_a_time(tmp_path):
    import sys
    import time

    from bondval.api.jobs import JobBusy, JobRunner

    r = JobRunner(tmp_path / "logs", cwd=tmp_path)
    j = r.start("demo", [sys.executable, "-c", "import time; print('hello'); time.sleep(1)"])
    with pytest.raises(JobBusy):
        r.start("demo", [sys.executable, "-c", "print(1)"])
    for _ in range(100):
        if j.state != "running":
            break
        time.sleep(0.1)
    d = j.to_dict()
    assert d["state"] == "done" and d["returncode"] == 0 and "hello" in d["log_tail"]
    bad = r.start("demo", [sys.executable, "-c", "raise SystemExit(3)"])
    for _ in range(100):
        if bad.state != "running":
            break
        time.sleep(0.1)
    assert bad.state == "failed" and bad.returncode == 3


def test_history_window_ends_at_the_requested_day(client):
    h = client.get("/history/INE001A07011", params={"days": 10, "ticket": 5, "end": "2025-06-11"}).json()
    assert h["valuations"] and max(p["date"] for p in h["valuations"]) <= "2025-06-11"
    assert all(p["date"] <= "2025-06-11" for p in h["prints"])
    assert client.get("/history/INE001A07011", params={"end": "nope"}).status_code == 400


@pytest.mark.parametrize("method,url,body", [
    ("get", "/value?isin=INE001A07011&as_of=9999-12-31&ticket=5", None),
    ("get", "/value?isin=INE001A07011&as_of=0001-01-01&ticket=5", None),
    ("get", "/history/INE001A07011?end=0001-01-03", None),
    ("get", "/history/INE001A07011?end=9999-12-31", None),
    ("get", "/api/universe?as_of=0001-01-01", None),
    ("post", "/api/batch", {"isins": 5, "as_of": "2025-06-11", "ticket": 5}),
    ("post", "/api/batch", {"isins": ["INE001A07011"], "as_of": "9999-12-31", "ticket": 5}),
])
def test_extreme_inputs_are_client_errors_not_500s(client, method, url, body):
    r = client.get(url) if method == "get" else client.post(url, json=body)
    assert 400 <= r.status_code < 500, (url, r.status_code, r.text[:200])


@pytest.mark.parametrize("url", ["/api/jobs/bench", "/api/reload"])
def test_state_changing_posts_need_json(client, url):
    # a cross-site "simple request" (no body or text/plain) must not start jobs or reload; the UI always sends JSON
    r = client.post(url, headers={"Origin": "https://evil.example"})
    assert r.status_code == 415
    r = client.post(url, content="x", headers={"Content-Type": "text/plain"})
    assert r.status_code == 415


def test_history_reports_the_fitted_period(client):
    r = client.get("/history/INE001A07011", params={"days": 10, "ticket": 5, "end": "2025-06-11"})
    assert r.status_code == 200 and "fitted_through" in r.json()


@pytest.mark.parametrize("kind,call", [
    ("batch", lambda c: c.post("/api/batch", json={"isins": ["INE001A07011"], "as_of": "2025-06-11", "ticket": 5})),
    ("history", lambda c: c.get("/history/INE001A07011", params={"days": 10, "ticket": 5, "end": "2025-06-10"})),
])
def test_heavy_requests_get_429_when_all_slots_are_busy(client, kind, call):
    # stress workloads: past the concurrency cap a heavy request is turned away at once (Retry-After) instead of
    # queueing and slowing every other request; seen before: 8 parallel batches pushed /value from 0.04 s to 3.9 s
    slots = client.app.state.heavy_slots[kind]
    held = 0
    while slots.acquire(blocking=False):
        held += 1
    try:
        r = call(client)
        assert r.status_code == 429 and "retry-after" in r.headers
    finally:
        for _ in range(held):
            slots.release()
    assert call(client).status_code == 200


def test_oversized_request_bodies_are_rejected_before_parsing(client):
    from bondval.api.app import MAX_BODY_BYTES

    big = b'{"isins": "' + b"x" * (MAX_BODY_BYTES + 10) + b'"}'
    r = client.post("/api/batch", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    r = client.post("/api/batch", content=iter([big[:500_000], big[500_000:]]), headers={"Content-Type": "application/json"})
    assert r.status_code == 413  # chunked upload, no Content-Length: counted while streaming


def test_warm_up_values_a_bond_so_the_first_request_is_fast(client):
    from bondval.api.app import warm_up

    assert warm_up(client.app.state.engine_ref()) >= 0.0
