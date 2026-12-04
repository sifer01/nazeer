from __future__ import annotations

import logging
import unicodedata
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from enum import StrEnum
from importlib.resources import files
from time import perf_counter
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import AfterValidator, BaseModel, Field

from nazeer import telemetry
from nazeer.application.answer import AnswerService, Refusal
from nazeer.application.search import Mode, SearchService
from nazeer.bootstrap import Container
from nazeer.data.writers import WriterUnavailable
from nazeer.domain.jurisdictions import JURISDICTIONS
from nazeer.domain.models import SearchResult


class Source(BaseModel):
    id: str
    title: str
    court: str
    decided_on: date
    jurisdiction: str
    source: str
    passage: str


class Hit(Source):
    score: float
    ranks: dict[str, int]


class SearchResponse(BaseModel):
    query: str
    mode: Mode
    hits: list[Hit]
    notice: str


class AnswerClaim(BaseModel):
    text: str
    quote: str
    source: Source


class AnswerResponse(BaseModel):
    question: str
    answered: bool
    refusal: Refusal | None
    claims: list[AnswerClaim]
    notice: str


log = logging.getLogger("nazeer")
JurisdictionCode = StrEnum("JurisdictionCode", {code: code for code in JURISDICTIONS})


def usable(value: str) -> str:
    """Refuse control characters and lone surrogates, which the database and JSON replies cannot carry."""
    if any(unicodedata.category(c) in ("Cc", "Cs") and c not in "\t\n\r" for c in value):
        raise ValueError("contains characters that cannot be searched")
    return value


Usable = AfterValidator(usable)


class Question(BaseModel):
    question: Annotated[str, Field(min_length=3, max_length=500, pattern=r"\S"), Usable]
    jurisdiction: JurisdictionCode | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    telemetry.configure_tracing()
    app.state.container = Container()
    try:
        app.state.container.warm_up()
        yield
    finally:
        app.state.container.close()


app = FastAPI(
    title="Nazeer",
    description="Nazeer is a case-law search engine for English-language judgments, with support for multiple jurisdictions.",
    version="0.1.0",
    lifespan=lifespan,
    # FastAPI's own tracing records whole query strings, rejected input and exception messages. telemetry.py replaces it.
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False, "auto_configure": False},
)
STATIC = files("nazeer.api").joinpath("static")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.middleware("http")
async def observe(request: Request, call_next) -> Response:
    """Count and time every request. Only the route's pattern is recorded, never the address or query."""
    start, status = perf_counter(), 500
    method = request.method if request.method in ("GET", "POST", "HEAD", "OPTIONS") else "OTHER"
    with telemetry.tracer.start_as_current_span("http", kind=trace.SpanKind.SERVER) as span:
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            span.update_name(f"{method} {route}")
            span.set_attributes({"http.request.method": method, "http.route": route, "http.response.status_code": status})
            telemetry.REQUESTS.labels(method, route, str(status)).inc()
            telemetry.LATENCY.labels(route).observe(perf_counter() - start)


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Say what was wrong without echoing the input back, which may not even be encodable.
    detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


@app.exception_handler(psycopg.OperationalError)  # includes a connection pool that has run out of time
def database_unavailable(request: Request, exc: psycopg.OperationalError) -> JSONResponse:
    log.error("database unavailable: %s", type(exc).__name__)
    return JSONResponse({"detail": "The database is unavailable. Try again shortly."}, status_code=503)


def search_service(request: Request) -> SearchService:
    return request.app.state.container.search


def answer_service(request: Request) -> AnswerService:
    return request.app.state.container.answer


def source_fields(r: SearchResult) -> dict:
    return {
        "id": r.document_id,
        "title": r.title,
        "court": r.court,
        "decided_on": r.decided_on,
        "jurisdiction": r.jurisdiction,
        "source": r.source,
        "passage": r.passage,
    }


def notice(jurisdictions: set[str]) -> str:
    extra = {JURISDICTIONS[code].notice for code in jurisdictions} - {""}
    return " ".join(["Research aid only. Not legal advice.", *sorted(extra)])


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    headers = {
        "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
    }
    return FileResponse(str(STATIC.joinpath("index.html")), headers=headers)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> dict[str, str]:
    """Whether requests can be served: the database answers and has been migrated."""
    try:
        with request.app.state.container.pool.connection(timeout=2) as conn:
            conn.execute("SELECT 1 FROM documents LIMIT 1")
    except Exception as exc:  # any failure means "not ready"; the reason is not for the caller
        raise HTTPException(503, "not ready") from exc
    return {"status": "ready"}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(telemetry.REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.get("/jurisdictions")
def jurisdictions() -> dict[str, str]:
    return {j.code: j.name for j in JURISDICTIONS.values()}


@app.get("/search")
def search(
    q: Annotated[str, Query(min_length=3, max_length=500, pattern=r"\S"), Usable],
    service: Annotated[SearchService, Depends(search_service)],
    mode: Mode = Mode.HYBRID,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
    jurisdiction: JurisdictionCode | None = None,
) -> SearchResponse:
    found = service.search(q, mode, limit, jurisdiction.value if jurisdiction else None)
    hits = [Hit(**source_fields(r), score=r.score, ranks=r.ranks) for r in found]
    return SearchResponse(query=q, mode=mode, hits=hits, notice=notice({r.jurisdiction for r in found}))


@app.post("/answers")
def answer(body: Question, service: Annotated[AnswerService, Depends(answer_service)]) -> AnswerResponse:
    """Answer from retrieved judgments, with a checked quote for each claim, or refuse."""
    try:
        result = service.answer(body.question, body.jurisdiction.value if body.jurisdiction else None)
    except WriterUnavailable as exc:
        telemetry.ANSWERS.labels("unavailable").inc()
        raise HTTPException(503, "The answer model is unavailable. Search still works.") from exc
    telemetry.ANSWERS.labels(result.refusal.value if result.refusal else "answered").inc()
    for reason in result.dropped:
        telemetry.DROPPED.labels(reason).inc()
    claims = [AnswerClaim(text=c.text, quote=c.quote, source=Source(**source_fields(c.source))) for c in result.claims]
    return AnswerResponse(
        question=body.question,
        answered=bool(claims),
        refusal=result.refusal,
        claims=claims,
        notice=notice({c.source.jurisdiction for c in result.claims}),
    )
