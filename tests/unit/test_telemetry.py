import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_answers import GOOD, service

from nazeer import telemetry
from nazeer.api.app import answer_service, app, search_service

SECRET = "zebrafinch"


@pytest.fixture(scope="module")
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)  # can be set once per process
    return exporter


@pytest.fixture
def client():
    app.dependency_overrides[answer_service] = lambda: service(GOOD)
    yield TestClient(app)
    app.dependency_overrides.clear()


def sample(name, **labels):
    return telemetry.REGISTRY.get_sample_value(name, labels) or 0


def test_requests_outcomes_and_stages_are_counted(client):
    requests = {"method": "POST", "route": "/answers", "status": "200"}
    before = sample("nazeer_http_requests_total", **requests), sample("nazeer_answers_total", outcome="answered")
    client.post("/answers", json={"question": f"{SECRET} law"})
    assert sample("nazeer_http_requests_total", **requests) == before[0] + 1
    assert sample("nazeer_answers_total", outcome="answered") == before[1] + 1
    assert sample("nazeer_stage_seconds_count", stage="answer.write") >= 1
    text = client.get("/metrics").text
    assert "nazeer_http_request_seconds_bucket" in text and SECRET not in text


def test_unknown_paths_and_methods_do_not_create_new_labels(client):
    client.get(f"/{SECRET}")
    client.request("PROPFIND", f"/{SECRET}")
    assert sample("nazeer_http_requests_total", method="GET", route="unmatched", status="404") >= 1
    assert SECRET not in client.get("/metrics").text


def test_spans_nest_under_the_request_and_never_hold_the_question(client, spans):
    spans.clear()
    client.post("/answers", json={"question": f"{SECRET} law"})
    finished = {s.name: s for s in spans.get_finished_spans()}
    root = finished["POST /answers"]
    for name in ("search.lexical", "search.vector", "answer.write", "answer.check"):
        assert finished[name].context.trace_id == root.context.trace_id
    recorded = " ".join(f"{s.name} {dict(s.attributes)} {s.events}" for s in finished.values())
    assert SECRET not in recorded


def test_query_strings_and_rejected_input_never_reach_a_span(client, spans):
    """FastAPI has its own tracing, which records whole query strings. It must stay off."""
    app.dependency_overrides[search_service] = lambda: service(GOOD).search
    spans.clear()
    assert client.get("/search", params={"q": SECRET}).status_code == 200
    assert client.get("/search", params={"q": SECRET, "mode": "nonsense"}).status_code == 422
    finished = spans.get_finished_spans()
    assert {s.name for s in finished if s.parent is None} == {"GET /search"}
    assert not [s.name for s in finished if s.name.startswith("fastapi")]
    assert SECRET not in " ".join(s.to_json() for s in finished)


def test_tracing_is_off_without_an_endpoint(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert telemetry.configure_tracing() is False


def test_models_load_before_the_app_serves_and_the_pool_closes(monkeypatch):
    calls = []

    class Fake:
        def warm_up(self):
            calls.append("warm")

        def close(self):
            calls.append("close")

    monkeypatch.setattr("nazeer.api.app.Container", Fake)
    with TestClient(app):
        assert calls == ["warm"]
    assert calls == ["warm", "close"]
    del app.state.container


def test_ready_reports_failure_without_saying_why():
    class Broken:
        def connection(self, timeout):
            raise RuntimeError("password is hunter2")

    app.state.container = type("C", (), {"pool": Broken()})()
    try:
        response = TestClient(app).get("/ready")
        assert response.status_code == 503 and "hunter2" not in response.text
    finally:
        del app.state.container
