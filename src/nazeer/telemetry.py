"""Prometheus metrics and OpenTelemetry tracing.

Nothing here records what a person typed: labels and span attributes hold names, counts and outcomes only. Tracing is
off unless OTEL_EXPORTER_OTLP_ENDPOINT is set, and then needs the "telemetry" extra.
"""

from __future__ import annotations

import os

from opentelemetry import trace
from prometheus_client import CollectorRegistry, Counter, Histogram

tracer = trace.get_tracer("nazeer")

REGISTRY = CollectorRegistry()
_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 120)
REQUESTS = Counter("nazeer_http_requests_total", "HTTP requests", ["method", "route", "status"], registry=REGISTRY)
LATENCY = Histogram("nazeer_http_request_seconds", "HTTP request time", ["route"], buckets=_BUCKETS, registry=REGISTRY)
STAGES = Histogram("nazeer_stage_seconds", "Time in each search and answer stage", ["stage"], buckets=_BUCKETS, registry=REGISTRY)
ANSWERS = Counter("nazeer_answers_total", "Answer requests by outcome", ["outcome"], registry=REGISTRY)
DROPPED = Counter("nazeer_claims_dropped_total", "Drafted claims rejected by the quote check", ["reason"], registry=REGISTRY)


class stage:
    """Time one pipeline stage as both a span and a histogram sample."""

    def __init__(self, name: str):
        self.timer, self.span = STAGES.labels(name).time(), tracer.start_as_current_span(name)

    def __enter__(self):
        self.timer.__enter__()
        return self.span.__enter__()

    def __exit__(self, *exc):
        self.span.__exit__(*exc)
        self.timer.__exit__(*exc)
        return False


def configure_tracing() -> bool:
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "nazeer")})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True
