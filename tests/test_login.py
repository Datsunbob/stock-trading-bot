import pytest
from fastapi.testclient import TestClient

from tradebots import config, server


@pytest.fixture
def web(monkeypatch):
    monkeypatch.setattr(config, "DASH_PASSWORD", "aB-3xyz")
    monkeypatch.setattr(config, "DASH_USER", "paper")
    return TestClient(server.app, follow_redirects=False)  # not entered, so the bots never start


def test_locked_until_signed_in(web):
    assert "Sign in" in web.get("/").text and web.get("/api/state").status_code == 401 and web.get("/charts.js").status_code == 401
    web.cookies.set("signed_in", "guess")
    assert web.get("/charts.js").status_code == 401


@pytest.mark.parametrize("typed", ["aB-3xyz", " aB-3xyz \n", '"aB-3xyz"', "DASH_PASSWORD=aB-3xyz"])
def test_pasted_password_signs_in(web, typed):
    r = web.post("/login", data={"password": typed})
    assert r.status_code == 303 and web.get("/charts.js").status_code == 200


@pytest.mark.parametrize("typed", ["", "ab-3xyz", "DASH_PASSWORD", "wrong"])
def test_wrong_password_is_refused(web, typed):
    assert web.post("/login", data={"password": typed}).status_code == 401 and web.get("/charts.js").status_code == 401


def test_scripts_can_use_a_header(web):
    assert web.get("/charts.js", auth=("Paper", "aB-3xyz ")).status_code == 200 and web.get("/charts.js", auth=("paper", "no")).status_code == 401
