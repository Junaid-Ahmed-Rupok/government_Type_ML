import io
import json

import pytest

from govtype.cli import main
from govtype.predictor import InvalidProfile


def test_prediction_is_coherent(predictor, profile):
    result = predictor.predict(profile)
    assert result.most_likely == "Democracy"
    assert result.most_likely in result.plausible
    assert sum(result.probabilities.values()) == pytest.approx(1, abs=1e-3)
    assert len(result.drivers) == 6


def test_decimals_are_accepted_over_http(client, profile):
    """v1's form only accepted whole numbers, which ruled out most real inputs."""
    response = client.post("/api/v1/predict", json=profile | {"democracy_score": 8.37})
    assert response.status_code == 200
    assert response.get_json()["most_likely"] == "Democracy"


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"literacy_rate": 101}, "literacy_rate"),
        ({"literacy_rate": "high"}, "literacy_rate"),
        ({"literacy_rate": float("nan")}, "literacy_rate"),
        ({"literacy_rate": True}, "literacy_rate"),
        ({"literacy_rate": None}, "literacy_rate"),
        ({"freedom_status": "Unknown"}, "freedom_status"),
        ({"freedom_status": ["Free"]}, "freedom_status"),
        ({"shoe_size": 42}, "shoe_size"),
    ],
)
def test_bad_input_names_the_field(predictor, profile, change, field):
    with pytest.raises(InvalidProfile) as caught:
        predictor.predict(profile | change)
    assert set(caught.value.errors) == {field}


def test_api_reports_every_problem_at_once(client, predictor):
    response = client.post("/api/v1/predict", json={})
    assert response.status_code == 422
    assert len(response.get_json()["fields"]) == len(predictor.features)


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"json": [1, 2]}, 422),
        ({"data": "{", "content_type": "application/json"}, 400),
        ({"data": "x=1"}, 415),
        ({"data": b"x" * 20_000, "content_type": "application/json"}, 413),
    ],
)
def test_malformed_requests_are_client_errors(client, kwargs, status):
    assert client.post("/api/v1/predict", **kwargs).status_code == status


def test_page_health_and_profiles(client, predictor):
    page = client.get("/")
    assert page.status_code == 200
    assert all(f'name="{f.name}"' in page.text for f in predictor.features)
    assert "default-src 'self'" in page.headers["Content-Security-Policy"]
    assert client.get("/health").get_json()["status"] == "ok"
    for body in client.get("/api/v1/profiles").get_json().values():
        assert client.post("/api/v1/predict", json=body).status_code == 200


def test_cli_predict(monkeypatch, capsys, profile):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(profile)))
    assert main(["predict"]) == 0
    assert json.loads(capsys.readouterr().out)["most_likely"] == "Democracy"


def test_cli_reports_bad_input(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    assert main(["predict"]) == 2
    assert "is required" in capsys.readouterr().err
