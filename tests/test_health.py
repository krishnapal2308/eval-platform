import pytest
from fastapi.testclient import TestClient

from eval_platform.main import app


def test_health_ok_when_database_answers() -> None:
    """Needs Postgres running: docker compose up -d --wait postgres"""
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_503_when_database_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    # Nothing listens on port 1, so the connection is refused.
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql+asyncpg://eval:eval@localhost:1/eval"
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}


def test_health_503_when_password_is_wrong(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setenv(
        "DATABASE_URL", "postgresql+asyncpg://eval:wrong@localhost:5432/eval"
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}
