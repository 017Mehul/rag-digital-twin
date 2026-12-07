"""Single FastAPI entrypoint for the RAG Digital Twin portfolio demo."""
from __future__ import annotations

import logging
import os
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
import hashlib
import secrets
import tempfile
from threading import Lock, RLock
from typing import Any

from starlette.concurrency import run_in_threadpool

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from api.limits import BodyBudget
from api.runtime import SessionCapacityReached, create_session, get_session_pipeline

app = FastAPI(title="RAG Digital Twin API", version="1.6.0")
app.add_middleware(BodyBudget)
logger = logging.getLogger("rag_digital_twin.api")

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILE_BYTES = 4 * 1024 * 1024
SESSION_COOKIE = "rag_session"
CSRF_COOKIE = "rag_csrf"
SESSION_TTL_SECONDS = int(os.getenv("RAG_SESSION_TTL_SECONDS", "1800"))

_RATE_WINDOW_SECONDS = 60
_DEFAULT_QUERY_RATE_LIMIT = 30
_DEFAULT_INGEST_RATE_LIMIT = 3
_requests_by_client: dict[tuple[str, str], deque[float]] = defaultdict(deque)
_MAX_RATE_LIMIT_BUCKETS = 10_000
_rate_state_lock = Lock()
_pipeline_registry_lock = Lock()


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int | None = Field(default=None, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


def _rate_limit(request: Request, action: str, default_limit: int) -> None:
    try:
        env_name = "RAG_INGEST_RATE_LIMIT" if action == "ingest" else "RAG_QUERY_RATE_LIMIT"
        limit = max(1, int(os.getenv(env_name, str(default_limit))))
    except ValueError:
        limit = default_limit

    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _rate_state_lock:
        key = (action, client)
        if key not in _requests_by_client and len(_requests_by_client) >= _MAX_RATE_LIMIT_BUCKETS:
            stale = [entry for entry, values in _requests_by_client.items()
                     if not values or now - values[-1] >= _RATE_WINDOW_SECONDS]
            for entry in stale:
                _requests_by_client.pop(entry, None)
            if len(_requests_by_client) >= _MAX_RATE_LIMIT_BUCKETS:
                raise HTTPException(status_code=503, detail="Request capacity reached.",
                                    headers={"Retry-After": str(_RATE_WINDOW_SECONDS)})
        bucket = _requests_by_client[key]
        while bucket and now - bucket[0] >= _RATE_WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(status_code=429, detail="Too many requests. Please try again shortly.",
                                headers={"Retry-After": str(_RATE_WINDOW_SECONDS)})
        bucket.append(now)


def _pipeline_guard(pipeline: Any):
    with _pipeline_registry_lock:
        lock = getattr(pipeline, "_demo_operation_lock", None)
        if lock is None:
            lock = pipeline._demo_operation_lock = RLock()
        return lock


def _validate_csrf(request: Request) -> None:
    """Reject cross-site browser requests while keeping CLI/API clients usable."""
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    candidate = origin
    if not candidate and referer:
        from urllib.parse import urlsplit
        parsed = urlsplit(referer)
        candidate = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else None
    if not candidate:
        return
    allowed = {item.strip().rstrip("/") for item in os.getenv("RAG_ALLOWED_ORIGINS", "").split(",") if item.strip()}
    allowed.add(str(request.base_url).rstrip("/"))
    if candidate.rstrip("/") not in allowed:
        raise HTTPException(status_code=403, detail="Cross-site request blocked.")
    csrf_cookie = request.cookies.get(CSRF_COOKIE)
    csrf_header = request.headers.get("X-CSRF-Token")
    if not csrf_cookie or not csrf_header or not secrets.compare_digest(csrf_cookie, csrf_header):
        raise HTTPException(status_code=403, detail="CSRF validation failed.")


def _validate_upload(filename: str, content: bytes, suffix: str) -> None:
    if len(filename) > 255 or any(ord(char) < 32 for char in filename):
        raise HTTPException(status_code=400, detail="Filename is invalid.")
    if suffix == ".pdf" and not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="The uploaded PDF content is invalid.")
    if suffix == ".txt":
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="The uploaded text file is not valid UTF-8.") from exc
        if b"\x00" in content:
            raise HTTPException(status_code=400, detail="The uploaded text file contains invalid binary data.")


def _session_pipeline(request: Request) -> Any:
    pipeline = get_session_pipeline(request.cookies.get(SESSION_COOKIE))
    if pipeline is None:
        raise HTTPException(
            status_code=400,
            detail="Your demo session has expired. Upload a document to start a new session.",
        )
    return pipeline


def response_payload(response: Any) -> dict[str, Any]:
    return {
        "response_text": getattr(response, "response_text", ""),
        "sources": list(getattr(response, "sources", []) or []),
        "confidence_score": getattr(response, "confidence_score", None),
        "context_used": getattr(response, "context_used", False),
        "model_used": getattr(response, "model_used", None),
        "generation_time": getattr(response, "generation_time", None),
        "answer_status": getattr(response, "answer_status", "legacy"),
        "evidence": list(getattr(response, "evidence", []) or []),
    }


def build_document_summary(pipeline: Any) -> list[dict[str, Any]]:
    store = pipeline.vector_store
    grouped: dict[str, dict[str, Any]] = {}
    for item in getattr(store, "metadata_store", []) or []:
        chunk = item.get("chunk") or {}
        source = str(item.get("source_file") or chunk.get("source_file") or "Unknown document")
        entry = grouped.setdefault(
            source,
            {
                "name": Path(source).name,
                "path": source,
                "type": Path(source).suffix.lstrip(".").upper() or "OTHER",
                "chunks": 0,
                "date_added": chunk.get("created_at") or item.get("created_at"),
                "status": "Indexed",
            },
        )
        entry["chunks"] += 1
    return sorted(grouped.values(), key=lambda item: str(item.get("date_added") or ""), reverse=True)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        if request.method in {"GET", "HEAD"} and not request.cookies.get(CSRF_COOKIE):
            response.set_cookie(CSRF_COOKIE, secrets.token_urlsafe(32), httponly=False, samesite="lax", secure=os.getenv("VERCEL") == "1", path="/")
    if request.url.scheme == "https" or os.getenv("VERCEL") == "1":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    pipeline = get_session_pipeline(request.cookies.get(SESSION_COOKIE))
    if pipeline is None:
        return {"health": "ready", "healthy": True, "mode": "temporary-session-demo", "documents": 0}
    try:
        status = pipeline.get_system_status()
        return {
            "health": status.health.value,
            "healthy": status.is_healthy(),
            "mode": "temporary-session-demo",
            "documents": len(pipeline.vector_store),
        }
    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(status_code=503, detail="RAG service unavailable.") from exc


@app.post("/api/ingest")
async def ingest(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    _rate_limit(request, "ingest", _DEFAULT_INGEST_RATE_LIMIT)
    _validate_csrf(request)

    filename = Path(file.filename or "document").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Supported files: PDF, TXT.")

    content = await file.read(MAX_FILE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File size must be 4 MB or less.")
    _validate_upload(filename, content, suffix)

    document_id = hashlib.sha256(content).hexdigest()
    session_id = request.cookies.get(SESSION_COOKIE)
    pipeline = get_session_pipeline(session_id or "")
    if pipeline is None:
        try:
            session_id, pipeline = await run_in_threadpool(create_session)
        except SessionCapacityReached as exc:
            raise HTTPException(status_code=503, detail="Temporary sessions are at capacity.",
                                headers={"Retry-After": "60"}) from exc
        response.set_cookie(
            SESSION_COOKIE,
            session_id,
            httponly=True,
            samesite="lax",
            secure=os.getenv("VERCEL") == "1",
        )

    return await run_in_threadpool(_ingest_document, pipeline, content, suffix, filename, document_id)


def _ingest_document(pipeline: Any, content: bytes, suffix: str, filename: str, document_id: str):
    # Preserve document limits and FAISS consistency across same-session requests.
    with _pipeline_guard(pipeline):
        existing_document_ids = set(getattr(pipeline, "_demo_document_ids", set()))
        if document_id in existing_document_ids:
            return {
                "success": True,
                "filename": filename,
                "documents": 0,
                "chunks": 0,
                "embeddings": 0,
                "message": f"{filename} has identical content already indexed in this session; no duplicate was added.",
            }
        if len(existing_document_ids) >= 5:
            raise HTTPException(status_code=429, detail="This demo session allows up to 5 unique documents.", headers={"Retry-After": str(SESSION_TTL_SECONDS)})

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            temporary.write(content)
            temporary_path = Path(temporary.name)

        try:
            metadata = {
                "document_id": document_id,
                "source_file": filename,
                "content_sha256": document_id,
            }
            result = pipeline.ingest_documents(
                [str(temporary_path)],
                metadata_by_file={str(temporary_path): metadata},
                persist=False,
            )
            successful = int(getattr(result, "successful_documents", 0))
            failures = list(getattr(result, "errors", []) or [])
            failed_documents = getattr(result, "failed_documents", {}) or {}
            if not successful and failed_documents:
                if hasattr(failed_documents, "values"):
                    failures.extend(str(value) for value in failed_documents.values())
                else:
                    failures.append(str(failed_documents))
            if not successful:
                raise HTTPException(status_code=422, detail="Document could not be indexed.")
            existing_document_ids.add(document_id)
            pipeline._demo_document_ids = existing_document_ids
            pipeline._demo_upload_count = len(existing_document_ids)
            return {
                "success": True,
                "filename": filename,
                "documents": successful,
                "chunks": int(getattr(result, "total_chunks", 0)),
                "embeddings": int(getattr(result, "total_embeddings", 0)),
                "message": f"{filename} was indexed for this temporary session.",
            }
        finally:
            temporary_path.unlink(missing_ok=True)


@app.post("/api/query")
def query(request: Request, payload: QueryRequest) -> dict[str, Any]:
    _rate_limit(request, "query", _DEFAULT_QUERY_RATE_LIMIT)
    _validate_csrf(request)
    pipeline = _session_pipeline(request)
    if len(pipeline.vector_store) <= 0:
        raise HTTPException(
            status_code=400,
            detail="No documents are available. Please add a document to the current session first.",
        )
    try:
        with _pipeline_guard(pipeline):
            return response_payload(
                pipeline.query(payload.query, k=payload.k, threshold=payload.threshold)
            )
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail="Query processing failed.") from exc


@app.get("/api/dashboard")
def dashboard(request: Request) -> dict[str, Any]:
    pipeline = get_session_pipeline(request.cookies.get(SESSION_COOKIE))
    if pipeline is None:
        return {
            "health": "ready",
            "healthy": True,
            "documents": 0,
            "chunks": 0,
            "questions": 0,
            "uptime_seconds": 0,
            "metrics": {},
            "components_status": {},
            "documents_list": [],
            "document_types": {},
        }

    try:
        status = pipeline.get_system_status()
        metrics = dict(status.performance_metrics)
        documents_list = build_document_summary(pipeline)
        return {
            "health": status.health.value,
            "healthy": status.is_healthy(),
            "documents": len(documents_list),
            "chunks": len(pipeline.vector_store),
            "questions": int(metrics.get("queries_processed_total", 0)),
            "uptime_seconds": round(float(status.uptime_seconds), 2),
            "metrics": metrics,
            "components_status": dict(status.components_status),
            "documents_list": documents_list,
            "document_types": dict(Counter(item["type"] for item in documents_list)),
        }
    except Exception as exc:
        logger.exception("Dashboard failed")
        raise HTTPException(status_code=503, detail="Dashboard unavailable.") from exc
