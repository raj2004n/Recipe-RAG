import pytest

from src.serve.routes import shutdown as shutdown_route


@pytest.fixture
def stop_calls(monkeypatch):
    """Capture the shutdown callback instead of signalling the test process."""
    calls = []
    monkeypatch.setattr(
        shutdown_route, "_stop_process", lambda: calls.append(True)
    )
    return calls


async def test_shutdown_accepts_public(client, auth_header, stop_calls):
    async with client as c:
        r = await c.post("/shutdown", headers=auth_header("public"))

    assert r.status_code == 200
    assert r.json() == {"status": "shutting_down"}
    assert stop_calls == [True]


async def test_shutdown_accepts_admin(client, auth_header, stop_calls):
    async with client as c:
        r = await c.post("/shutdown", headers=auth_header("admin"))

    assert r.status_code == 200
    assert r.json() == {"status": "shutting_down"}
    assert stop_calls == [True]


async def test_shutdown_rejects_missing_key(client, stop_calls):
    async with client as c:
        r = await c.post("/shutdown")

    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthenticated"
    assert stop_calls == []
