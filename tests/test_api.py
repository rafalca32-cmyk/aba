from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import api


app = api.app


class FakeModel:
    """Zastepczy model wykorzystywany podczas testow."""

    def __init__(self):
        self.predict_calls = 0
        self.predict_proba_calls = 0
        self.last_predict_shape = None

    def predict(self, obserwacja):
        self.predict_calls += 1
        self.last_predict_shape = obserwacja.shape

        return [1] * obserwacja.shape[0]

    def predict_proba(self, obserwacja):
        self.predict_proba_calls += 1

        return [[0.2, 0.8] for _ in range(obserwacja.shape[0])]


@pytest.fixture
def klient():

    poprzedni_model = getattr(app.state, "model", None)

    app.state.model = FakeModel()

    klient_testowy = TestClient(app)

    yield klient_testowy

    app.state.model = poprzedni_model


def test_health(klient):
    response = klient.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "model_zaladowany": True,
    }


def test_poprawna_predykcja(klient):
    dane = {
        "cechy": [1.0] * 30
    }

    response = klient.post("/predict", json=dane)

    assert response.status_code == 200

    wynik = response.json()

    assert wynik["klasa"] == 1
    assert wynik["prawdopodobienstwo"] == 0.8


def test_nieprawidlowa_liczba_cech(klient):
    dane = {
        "cechy": [1.0] * 29
    }

    response = klient.post("/predict", json=dane)

    assert response.status_code == 422


def test_model_info(klient, monkeypatch):

    class FakeMlflowClient:

        def __init__(self, tracking_uri):
            self.tracking_uri = tracking_uri

        def get_model_version_by_alias(self, name, alias):
            return SimpleNamespace(
                name="breast_cancer",
                version="1",
                run_id="test-run-123",
            )

        def get_run(self, run_id):
            return SimpleNamespace(
                data=SimpleNamespace(
                    metrics={
                        "accuracy": 0.97,
                        "f1_score": 0.95,
                    }
                )
            )

    monkeypatch.setattr(
        api,
        "MlflowClient",
        FakeMlflowClient,
    )

    response = klient.get("/model-info")

    assert response.status_code == 200

    wynik = response.json()

    assert wynik["nazwa_modelu"] == "breast_cancer"
    assert wynik["wersja"] == "1"
    assert wynik["metryki"]["accuracy"] == 0.97
    assert wynik["metryki"]["f1_score"] == 0.95
def test_predict_batch(klient):

    fake_model = app.state.model

    dane = {
        "obserwacje": [
            [1.0] * 30,
            [2.0] * 30,
            [3.0] * 30,
        ]
    }

    response = klient.post(
        "/predict-batch",
        json=dane,
    )

    assert response.status_code == 200

    wynik = response.json()

    assert len(wynik["predykcje"]) == 3

    for predykcja in wynik["predykcje"]:
        assert predykcja["klasa"] == 1
        assert predykcja["prawdopodobienstwo"] == 0.8

    assert fake_model.predict_calls == 1

    assert fake_model.last_predict_shape == (3, 30)

    assert fake_model.predict_proba_calls == 1