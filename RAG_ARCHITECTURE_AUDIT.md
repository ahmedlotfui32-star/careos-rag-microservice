# RAG_ARCHITECTURE_AUDIT.md — CareOS Medical RAG Service

**Generated:** 2026-12-07 · **Method:** direct source inspection (no assumptions).
Every claim cites `path:line`. Code blocks are verbatim.

**Verified by execution where noted:** the endpoint list was cross-checked against
`app.openapi()` from the running app; deletion call-graphs were checked with `grep`
across `app/` and `scripts/`.

> **Two premises in the request do not match this repository:**
> 1. There is **no `/delete` endpoint** and no HTTP deletion path at all (§6).
> 2. There is **no `/summary`** path — the summary endpoint is `/rag/patient-summary`.
> Both are documented below as they actually exist.

---

## 1. Project Tree & Entry Points

### 1.1 `app/` tree (line counts as of this audit)

```text
app/
├── __init__.py                       1
├── main.py                         247   FastAPI app factory, lifespan, middleware, handlers
├── config.py                       297   Settings (the ONLY env reader) + DOC_TYPE_HINT_KEYWORDS
├── logging_config.py                93   JSON formatter + request_id contextvar
├── api/
│   ├── __init__.py                   1
│   ├── deps.py                      34   require_api_key, require_model_ready
│   ├── health.py                    12   GET /health
│   ├── ratelimit.py                104   in-memory sliding-window limiter
│   └── routes.py                   219   /rag/ingest, /rag/ask, /rag/patient-summary
├── db/
│   ├── __init__.py                  62   engine factory, Base, additive SQLite migration
│   ├── manifest.py                 190   manifest read/write functions
│   └── models.py                    43   Document table
├── schemas/
│   ├── contract.py                 150   frozen Section-5 contract
│   ├── errors.py                   105   ApiError + factories
│   └── summary.py                   59   patient-summary schemas
└── services/
    ├── audit.py                    147   zero-PII JSONL audit
    ├── deidentify.py                50   IDs/phones/e-mails -> placeholders
    ├── embedder.py                 225   FastEmbed dense + BM25, length guard
    ├── evaluation.py               629   golden-set scoring + calibration (offline tooling)
    ├── generator.py                300   answer_question orchestration + citations
    ├── history.py                  127   chat-history clamp + follow-up rewrite
    ├── ingest_pipeline.py          247   chunk -> embed -> upsert -> delete-others
    ├── model_guard.py              118   startup signature/dimension checks
    ├── normalizer.py                60   shared text normalizer
    ├── patient_summary.py          467   doctor-brief orchestration
    ├── prompt.py                   207   system prompts, context blocks, messages
    ├── query_analyzer.py           156   latest/trend/filters detection
    ├── query_expander.py           228   LLM query variants (fallback-safe)
    ├── reindexer.py                 97   re-embed an existing collection
    ├── resolver.py                 167   doc_type/doc_date resolution
    ├── retriever.py                555   hybrid retrieval, modes, ordering
    ├── vectorstore.py              483   the ONLY qdrant_client importer
    ├── verifier.py                 194   post-generation grounding checks
    ├── chunking/
    │   ├── __init__.py              90   chunk_document dispatcher
    │   ├── base.py                 293   Child/Parent, prefixes, splitting, flatten
    │   ├── generic.py               47   fallback chunker
    │   ├── lab.py                  143   lab_result
    │   ├── prescription.py          78   prescription
    │   ├── report.py                76   medical_report + radiology
    │   └── session.py              154   session_report
    └── llm/
        ├── __init__.py              14
        ├── base.py                 319   LlmMessage/LlmResult, OpenAICompatibleProvider, LlmChain
        ├── factory.py               26   cached chain builder
        ├── gemini.py                22   fallback provider
        └── openrouter.py            18   primary provider
```

### 1.2 App initialization

`app/main.py:126-131`:

```python
def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    warn_if_llm_key_missing(settings)

    app = FastAPI(title="CareOS Medical RAG Service", version="0.1.0", lifespan=_lifespan)
```

Module-level instantiation (`app/main.py:243`): `app = create_app()`. The uvicorn
entry point (`app/main.py:246-247`) binds `127.0.0.1:8000`.

### 1.3 Startup / lifespan hooks

`app/main.py:30-36` — state is initialised **before** any work:

```python
@asynccontextmanager
async def _lifespan(app: FastAPI):
    settings = get_settings()
    app.state.embedder_ready = False
    app.state.collection_ready = False
    app.state.model_guard_ok = None
    app.state.model_guard_problems = []
```

**Hook 1 — manifest recovery** (`app/main.py:40-47`): rows stuck in `processing`
older than `RECOVERY_STALE_SECONDS` (default 900) are marked `failed`
(`error_code="stale_processing"`) by `manifest.recover_stuck`
(`app/db/manifest.py:180-190`). Failure here is logged, never fatal.

**Hook 2 — embedder warm-up** (`app/main.py:51-66`): only when
`EMBED_WARMUP_ON_STARTUP=true`. Runs `get_embedder().warmup()` in a worker thread.
`EmbedderDimensionError` re-raises (startup fails); other exceptions are logged
and the service keeps serving with `embedder_ready=False`.

**Hook 3 — collection + payload indexes** (`app/main.py:68-84`): only if the
embedder is ready. `vectorstore.ensure_collection()` creates the collection and
every payload index (idempotent, §5). A Qdrant outage logs
`collection_ensure_failed` and leaves `collection_ready=False` — **the service
still starts**.

**Hook 4 — model guard** (`app/main.py:86-102`): `model_guard.startup_check()`
compares the loaded embedder with the manifest and the collection. Problems set
`app.state.model_guard_ok = False`, which makes `require_model_ready`
(`app/api/deps.py`) return `503 model_mismatch` on all `/rag/*` routes.

> **Operational consequence:** with `EMBED_WARMUP_ON_STARTUP=false` (used by every
> test script), **no collection is created** and `ensure_collection` is never
> called. Ingest then returns `202` and fails in the background (§8, gap G4).

### 1.4 Middleware and error handlers

`app/main.py:133-160` — `request_context_middleware`: sanitises `X-Request-ID`
(`_sanitize_request_id`, `app/main.py:109-117`), sets `request.state.request_id`,
resets the contextvar in `finally`, echoes `X-Request-ID`, logs
`method/path/status/duration_ms` only.

`app/main.py:162-205` — three handlers:

| Handler | Line | Result |
| --- | --- | --- |
| `api_error_handler` | 162-165 | `exc.status_code` + `exc.to_body()` + `exc.headers` |
| `validation_error_handler` | 167-186 | **`400`** `invalid_request`, message built from `loc/type/msg` only |
| `unhandled_error_handler` | 188-201 | `500` `internal_error` |

### 1.5 Environment variables loaded

`app/config.py` is the only module that reads the environment
(`app/config.py:1-4`). `Settings` uses
`SettingsConfigDict(env_file=PROJECT_ROOT/".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True)`
(`app/config.py:31-38`). Required (no default, `Field(min_length=1)`):
`RAG_API_KEY`, `QDRANT_URL`, `OPENROUTER_API_KEY`.

| Variable | Default | Line |
| --- | --- | --- |
| `RAG_API_KEY` | *required* | 42 |
| `QDRANT_URL` | *required* | 46 |
| `QDRANT_API_KEY` | `""` | 47 |
| `COLLECTION_NAME` | `careos_medical_records` | 48 |
| `DENSE_DIM` | `384` | 51 |
| `QDRANT_TIMEOUT_SECONDS` | `15.0` | 53 |
| `QDRANT_RETRY_ATTEMPTS` | `3` | 55 |
| `QDRANT_RETRY_WAIT_SECONDS` | `0.5` | 56 |
| `DENSE_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 61 |
| `SPARSE_MODEL` | `Qdrant/bm25` | 62 |
| `EMBED_BATCH_SIZE` | `32` | 65 |
| `EMBED_WARMUP_ON_STARTUP` | `True` | 66 |
| `DB_URL` | `sqlite:///./rag_manifest.db` | 69 |
| `LLM_PROVIDER` | `openrouter` | 72 |
| `OPENROUTER_API_KEY` | *required* | 74 |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | 75 |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it:free` | 76 |
| `LLM_TEMPERATURE` | `0.1` | 77 |
| `LLM_TIMEOUT_SECONDS` | `60` | 78 |
| `LLM_MAX_TOKENS` | `2000` | 86 |
| `LLM_RETRY_ATTEMPTS` | `3` | 87 |
| `LLM_RETRY_WAIT_SECONDS` | `1.0` | 88 |
| `CLINIC_DEFAULT_LANGUAGE` | `ar` | 93 |
| `SUMMARY_DOCS_PER_TYPE` | `3` | 94 |
| `SUMMARY_MAX_DOCUMENTS` | `9` | 95 |
| `SUMMARY_MAX_CHARS` | `12000` | 97 |
| `QUERY_EXPANSION_ENABLED` | `True` | 103 |
| `QUERY_EXPANSION_MAX_VARIANTS` | `3` | 104 |
| `QUERY_EXPANSION_TIMEOUT_SECONDS` | `10.0` | 105 |
| `GEMINI_API_KEY` | `""` | 106 |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | 107 |
| `GEMINI_FALLBACK_MODEL` | `gemini-2.5-flash` | 108-110 |
| `WIDE_K` | `40` | 113 |
| `FINAL_PARENTS` | `5` | 114 |
| `RELEVANCE_FLOOR` | `0.0` | 120 |
| `RECENCY_WEIGHT` | `0.1` | 121 |
| `RECENCY_DECAY_DAYS` | `180` | 122 |
| `LATEST_KEYWORDS_EN` / `LATEST_KEYWORDS_AR` | see `app/config.py:125-132` | 125-132 |
| `TREND_KEYWORDS_EN` / `TREND_KEYWORDS_AR` | see `app/config.py:133-140` | 133-140 |
| `PARENT_MAX_CHARS` | `6000` | 141 |
| `CHILD_MAX_CHARS` | `480` | 144 |
| `HISTORY_MAX_MESSAGES` | `5` | 147 |
| `HISTORY_MAX_CHARS` | `1000` | 148 |
| `MAX_TEXT_CHARS` | `100000` | 151 |
| `DEIDENTIFY_ENABLED` | `True` | 152 |
| `RECOVERY_STALE_SECONDS` | `900` | 154 |
| `CORS_ALLOWED_ORIGINS` | `""` | 159 |
| `RATE_LIMIT_PER_MINUTE` | `60` | 161 |
| `AUDIT_ENABLED` | `True` | 163 |
| `AUDIT_LOG_PATH` | `logs/audit.jsonl` | 164 |
| `AUDIT_HASH_SALT` | `""` | 167 |
| `CLINIC_TIMEZONE` | `Africa/Cairo` | 170 |
| `LOG_LEVEL` | `INFO` | 171 |

---

## 2. All API Endpoints & Request/Response Schemas

Route inventory confirmed against `app.openapi()` (4 documented paths) plus the
static mount. There are **no** `/delete`, `/search`, `/documents`, or `/summary`
routes.

| # | Method | Path | File:line | Auth |
| --- | --- | --- | --- | --- |
| 1 | `GET` | `/health` | `app/api/health.py:10` | public |
| 2 | `POST` | `/rag/ingest` | `app/api/routes.py:74` | `X-API-Key` |
| 3 | `POST` | `/rag/ask` | `app/api/routes.py:136` | `X-API-Key` |
| 4 | `POST` | `/rag/patient-summary` | `app/api/routes.py:177` | `X-API-Key` |
| 5 | `GET` | `/ui` → `307 /ui/` | `app/main.py:213` | public |
| 6 | `GET` | `/ui/*` (StaticFiles) | `app/main.py:217` | public |
| 7 | `GET` | `/openapi.json`, `/docs`, `/redoc`, `/docs/oauth2-redirect` | FastAPI defaults | public |

Auth chain (`app/api/routes.py:39-41`, then route-level):

```python
router = APIRouter(
    dependencies=[Depends(require_api_key), Depends(require_rate_limit)]
)
```

### 2.1 `GET /health`

```python
@router.get("/health")
async def health() -> Any:
    return {"status": "ok", "service": "careos-rag", "phase": 0}
```

`200` body: `{"status":"ok","service":"careos-rag","phase":0}`. No parameters.

### 2.2 `POST /rag/ingest`

`app/api/routes.py:74-79`:

```python
@router.post("/rag/ingest", dependencies=[Depends(require_model_ready)])
async def ingest(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
) -> JSONResponse:
```

**Request — `IngestRequest`** (`app/schemas/contract.py:78-87`):

| Field | Type | Required | Default | Constraint |
| --- | --- | --- | --- | --- |
| `patient_id` | `str` | **yes** | — | `min_length=1, max_length=128` |
| `document_id` | `str` | **yes** | — | `min_length=1, max_length=128` |
| `uploaded_at` | `datetime` | **yes** | — | parsed by pydantic |
| `user_selected_type` | `DocType` | **yes** | — | one of 5 literals |
| `user_selected_date` | `date \| None` | no | `None` | strict `YYYY-MM-DD` |
| `ocr_output` | `OcrOutput \| None` | conditional | `None` | required unless session report |
| `session_report_data` | `SessionReportData \| None` | conditional | `None` | required only for `session_report` |

`DocType` (`app/schemas/contract.py:15-17`):
`"lab_result" | "prescription" | "radiology" | "medical_report" | "session_report"`.

`OcrOutput` (`app/schemas/contract.py:20-35`): `raw_text: str = Field(min_length=1)`
(plus a `field_validator` rejecting whitespace-only), `lines: list[str] = Field(default_factory=list)`,
`detected_doc_type: str | None = None`, `extracted_date: str | None = None`.

`SessionReportData` (`app/schemas/contract.py:38-54`): `extra="allow"`;
`full_report_text`, `chief_complaint`, `history_of_present_illness`,
`assessment_and_diagnosis`, `treatment_plan`, `consultation_date` (all
`str | None = None`), `approved_at: datetime | None = None`.

**Model validator** (`app/schemas/contract.py:89-110`): exactly one source;
`session_report` requires `session_report_data`; other types require
`ocr_output`; session data must contain a non-empty field.

**Success — `202`** (`app/api/routes.py:123-133`):

```python
    accepted = IngestAccepted(document_id=request.document_id, status="processing")
    ...
    return JSONResponse(status_code=202, content=accepted.model_dump())
```

Body: `{"document_id": "<id>", "status": "processing"}` (`IngestAccepted`,
`app/schemas/contract.py:113-115`).

**Synchronous or asynchronous?** — **asynchronous**. The only synchronous work is
the size check, resolution and the manifest write; chunking, embedding and the
Qdrant upsert run in a FastAPI `BackgroundTasks` task:

```python
    version = uuid.uuid4().hex
    manifest.create_processing(...)
    # The endpoint never waits for embedding or Qdrant: the manifest write
    # above is the last synchronous step before 202.
    background_tasks.add_task(
        process_document,
        request,
        doc_type,
        doc_date,
        date_source,
        version=version,
    )
```

(`app/api/routes.py:102-122`.) There is no Celery, no queue, no retry queue:
`BackgroundTasks` runs in the same process after the response is sent.

**Errors:** `400 invalid_request`, `400 empty_text`, `401 unauthorized`,
`413 text_too_large`, `429 rate_limited`, `500 internal_error`,
`503 model_mismatch`. `503 dependency_unavailable` is **not reachable** here —
`process_document` catches every exception and records it in the manifest
(`app/services/ingest_pipeline.py:235-247`).

### 2.3 `POST /rag/ask`

`app/api/routes.py:136-137`:

```python
@router.post("/rag/ask", dependencies=[Depends(require_model_ready)])
async def ask(request: AskRequest, http_request: Request) -> JSONResponse:
```

**Request — `AskRequest`** (`app/schemas/contract.py:132-138`):

| Field | Type | Required | Default | Constraint |
| --- | --- | --- | --- | --- |
| `patient_id` | `str` | **yes** | — | 1…128 |
| `doctor_query` | `str` | **yes** | — | 1…2000 |
| `chat_history` | `list[ChatMessage]` | no | `[]` | role ∈ {`user`,`assistant`} |
| `optional_filters` | `OptionalFilters` | no | `{}` | `doc_type`, `date_from` |

`OptionalFilters` (`app/schemas/contract.py:125-129`):
`doc_type: DocType | None = None`, `date_from: date | None = None`.

**Execution:** blocking work is moved off the event loop
(`app/api/routes.py:142-148`):

```python
    outcome = await asyncio.to_thread(
        answer_question,
        request.patient_id,
        request.doctor_query,
        request.chat_history,
        request.optional_filters,
    )
```

**Success — `200`** (`app/api/routes.py:163-174`): `AskResponse`
(`app/schemas/contract.py:148-150`) = `{"answer": str, "sources": [Source]}`,
`Source` = `{document_id, doc_type, doc_date, reference_snippet}`
(`app/schemas/contract.py:141-145`).

**Errors:** `400`, `401`, `429`, `500`, `503 dependency_unavailable` (reachable —
retrieval/LLM), `503 model_mismatch`.

### 2.4 `POST /rag/patient-summary`

`app/api/routes.py:177-180`. **Request — `PatientSummaryRequest`**
(`app/schemas/summary.py:42-50`):

| Field | Type | Required | Default | Constraint |
| --- | --- | --- | --- | --- |
| `patient_id` | `str` | **yes** | — | 1…128 |
| `language` | `Literal["ar","en"] \| None` | no | `None` → `CLINIC_DEFAULT_LANGUAGE` | — |
| `optional_filters` | `OptionalFilters` | no | `{}` | `doc_type`, `date_from` |
| `max_documents` | `int \| None` | no | `None` → `SUMMARY_MAX_DOCUMENTS` (9) | `ge=1, le=50` |

**Success — `200`** (`app/api/routes.py:204-219`): `PatientSummaryResponse`
(`app/schemas/summary.py:53-58`) = `{status, message, sections[], sources[]}`
where `status ∈ {ok, no_records, verification_failed}` and
`SummarySection = {key ∈ {medications,labs,reports,visits}, title, content, sources[]}`
(`app/schemas/summary.py:33-39`).

### 2.5 Status-code truth table

| Code | `code` | Source |
| --- | --- | --- |
| `200` | — | `/health`, `/rag/ask`, `/rag/patient-summary` |
| `202` | — | `/rag/ingest` |
| `400` | `invalid_request` | pydantic validation (remapped, `app/main.py:183-186`), model validators |
| `400` | `empty_text` | `app/schemas/contract.py:34,107` |
| `401` | `unauthorized` | `app/api/deps.py` |
| `413` | `text_too_large` | `app/api/routes.py:83-84` |
| `429` | `rate_limited` | `app/api/ratelimit.py` (+`Retry-After`) |
| `500` | `internal_error` | `app/main.py:188-201` |
| `503` | `dependency_unavailable` | `app/services/vectorstore.py:181`, `app/services/llm/base.py` |
| `503` | `model_mismatch` | `app/api/deps.py` |

**`403` and `422` are never returned.** `/openapi.json` still advertises `422` and
`200` for ingest — the document is wrong (§8, G6).

---

## 3. Date Handling & Priority Logic

### 3.1 The resolver

`app/services/resolver.py:126-167` is the single place a `doc_date` is produced.
Signature:

```python
def resolve_doc_date(
    *,
    user_selected_date: date | None,
    extracted_date: str | None,
    raw_text: str,
    uploaded_at: datetime,
    is_session_report: bool,
    consultation_date: str | None = None,
    approved_at: datetime | None = None,
    today: date | None = None,
) -> tuple[str, str]:
```

**OCR documents** (`app/services/resolver.py:157-167`):

| Priority | Source | `date_source` |
| --- | --- | --- |
| 1 | `user_selected_date` | `user` |
| 2 | `ocr_output.extracted_date` | `ocr` |
| 3 | date found in `raw_text` | `text` / `text_ambiguous` |
| 4 | `uploaded_at` in clinic TZ | `upload` |

**Session reports** (`app/services/resolver.py:143-155`) — never parses the
narrative:

| Priority | Source | `date_source` |
| --- | --- | --- |
| 1 | `user_selected_date` | `user` |
| 2 | `session_report_data.consultation_date` | `consultation` |
| 3 | clinic-TZ date of `approved_at` | `approval` |
| 4 | clinic-TZ date of `uploaded_at` | `approval_time` |

Range guard (`app/services/resolver.py:64-65`):

```python
def _in_valid_range(value: date | None, today: date) -> bool:
    return value is not None and date(1900, 1, 1) <= value <= today
```

Parsing (`app/services/resolver.py:68-84`): ISO `YYYY-MM-DD`, or `dd/mm/yyyy` /
`dd-mm-yyyy` **day-first**; `ambiguous=True` only when day and month are both ≤ 12.
Text scanning (`_dates_in_text`, `app/services/resolver.py:87-114`) prefers a date
within 60 characters **before** a `_DATE_KEYWORDS` term
(`("sample","collected","collection","examination","عينة")`,
`app/services/resolver.py:35`), then the earliest in reading order.

Time-zone conversion (`app/services/resolver.py:117-123`):

```python
def _clinic_date(value: datetime, tz: ZoneInfo) -> date:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(tz).date()
```

### 3.2 Where `doc_date` goes

| Destination | Location |
| --- | --- |
| Qdrant payload `doc_date` (ISO string) | `app/services/ingest_pipeline.py:198` |
| Manifest `doc_date`, `date_source`, `upload_date` | `app/services/ingest_pipeline.py:176-180` |
| Child prefix `[<doc_type> \| <doc_date>]` | `app/services/chunking/base.py:85-96` |
| Retrieval recency bonus | `app/services/retriever.py:223-229` |
| `latest` ordering | `app/services/retriever.py:500` |
| `trend` window + ordering | `app/services/retriever.py:482-493` |
| `date_from` hard filter | `app/services/vectorstore.py:108-113` (`DatetimeRange(gte=...)`) |
| LLM context header `[n] doc_type \| doc_date` | `app/services/prompt.py` (`build_context`) |
| Citation `Source.doc_date` | `app/services/generator.py:96-111` |

Recency formula (`app/services/retriever.py:223-229`):

```python
def _recency_bonus(doc_date: str | None, reference: date, weight: float, decay: int) -> float:
    if weight <= 0:
        return 0.0
    days = _age_days(doc_date, reference)
    if days is None:
        return 0.0
    return weight * math.exp(-days / max(1, decay))
```

`_age_days` uses the injected clinic clock, never `uploaded_at`
(`app/services/retriever.py:215-220`).

### 3.3 Mode-specific ordering (verbatim)

`app/services/retriever.py:482-516`:

```python
    if mode == "trend":
        window = effective_date_from
        in_window = [
            agg
            for agg in kept
            if window is None or (agg.doc_date or "") >= window
        ]
        in_window.sort(key=lambda a: (a.parent_score, a.relevance), reverse=True)
        selected = in_window[:limit]
        for agg in selected:
            agg.final_score = agg.parent_score
        selected.sort(key=lambda a: (a.doc_date or ""))
    elif mode == "latest":
        if not kept and hint is not None:
            # The soft hint hid every relevant parent: retry without it (D24).
            hint_retry = True
            candidates = collect(explicit_doc_type)
            kept = gated(candidates)
        kept.sort(key=lambda a: (a.doc_date or "", a.relevance), reverse=True)
        selected = kept[:limit]
        for agg in selected:
            agg.final_score = agg.relevance
    else:
        for agg in kept:
            agg.final_score = agg.parent_score + _recency_bonus(
                agg.doc_date, reference, float(settings.recency_weight),
                int(settings.recency_decay_days),
            )
        kept.sort(key=lambda a: (a.final_score, a.doc_date or ""), reverse=True)
        selected = kept[:limit]
```

---

## 4. Chunking & Context Injection Pipeline

### 4.1 Source-line selection

`app/services/chunking/__init__.py:19-27`:

```python
def _source_lines(request: IngestRequest, doc_type: str) -> list[str]:
    if doc_type == "session_report" and request.session_report_data is not None:
        full = (request.session_report_data.full_report_text or "").strip()
        return full.split("\n") if full else []
    ocr = request.ocr_output
    if ocr is None:
        return []
    if ocr.lines:
        return list(ocr.lines)
    return ocr.raw_text.split("\n")
```

`lines` wins over `raw_text`; a disagreement only logs
`ocr_lines_mismatch` (`app/services/chunking/__init__.py:30-42`).

### 4.2 Routing

`app/services/chunking/__init__.py:44-90`:

| `doc_type` | Chunker | Module |
| --- | --- | --- |
| `lab_result` | `chunk_lab` | `app/services/chunking/lab.py:84` |
| `prescription` | `chunk_prescription` | `app/services/chunking/prescription.py:60` |
| `medical_report`, `radiology` | `chunk_report` | `app/services/chunking/report.py:22` |
| `session_report` | `chunk_session` | `app/services/chunking/session.py:92` |
| anything else | `chunk_generic` | `app/services/chunking/generic.py:22` |

Any chunker exception falls back to `chunk_generic`; a second failure returns
`[]` (`app/services/chunking/__init__.py:69-88`). `chunk_document` returns
`flatten(parents)` — a **flat `list[Child]`**, not parents.

### 4.3 Parent/Child construction

`app/services/chunking/base.py:63-78`:

```python
@dataclass
class Child:
    """One embedded unit. Field order is part of the pipeline contract."""

    child_text: str
    raw_snippet: str
    parent_text: str
    parent_id: str
    child_index: int


@dataclass
class Parent:
    parent_id: str
    parent_text: str
    children: list[Child] = field(default_factory=list)
```

`parent_id` = `f"{document_id}#p{index}"` (`app/services/chunking/base.py:81-82`).

`build_parent` (`app/services/chunking/base.py:251-279`) is the **only** child
factory:

```python
    prefix = inject_context(doc_type, doc_date, "", section_label)
    available = max(1, settings.child_max_chars - len(prefix))
    ...
        for piece in split_long_text(str(raw), available):
            children.append(
                Child(
                    child_text=inject_context(doc_type, doc_date, piece, section_label),
                    raw_snippet=piece,
                    parent_text=parent_text,
                    parent_id=parent_id,
                    child_index=-1,
                )
            )
```

`child_index` stays `-1` until `flatten` (`app/services/chunking/base.py:282-293`).

### 4.4 Injected prefix

`app/services/chunking/base.py:85-96`:

```python
    normalized = normalize(text)
    if doc_type == "session_report":
        label = (section_label or "General").strip() or "General"
        return f"[session_report | {doc_date} | Section: {label}] {normalized}"
    return f"[{doc_type} | {doc_date}] {normalized}"
```

`section_label` is passed **only** by `chunk_session` (canonical labels from
`_KNOWN_LABELS`, `app/services/chunking/session.py:31-36`, or Title-Cased extra
fields). Lab/prescription/report/generic never pass it.

### 4.5 Validation and warnings on input text

| Check | Location | Effect |
| --- | --- | --- |
| `raw_text` non-whitespace | `app/schemas/contract.py:28-35` | `400 empty_text` |
| exactly one ingest source | `app/schemas/contract.py:89-110` | `400 invalid_request` |
| session data non-empty | `app/schemas/contract.py:106-109` | `400 empty_text` |
| `MAX_TEXT_CHARS` (100 000) | `app/api/routes.py:82-84` | `413 text_too_large` |
| `lines` vs `raw_text` mismatch | `app/services/chunking/__init__.py:30-42` | warning `ocr_lines_mismatch` |
| column-by-column OCR symptom | `app/services/chunking/lab.py:55-68` | warning `column_ocr_symptom` |
| session sections vs full text | `app/services/chunking/session.py:116-130` | warning `session_sections_mismatch` |
| parent over `PARENT_MAX_CHARS` | `app/services/chunking/session.py:148-153` | warning `session_parent_too_long` |
| child over `CHILD_MAX_CHARS` | `app/services/embedder.py:114-126` | `EmbedderInputTooLong` → ingest fails |

`lines` is **not** counted toward `MAX_TEXT_CHARS` — only `raw_text` is
(`_primary_text`, `app/api/routes.py:52-71`).

---

## 5. Qdrant Vector Store Integration

### 5.1 Client

`app/services/vectorstore.py:117-152` — one cached client per process
(`functools.lru_cache(maxsize=1)`), `QdrantClient(url=..., api_key=..., timeout=QDRANT_TIMEOUT_SECONDS)`.
`reset_client()` exists but is **never called by application code** (G5).

### 5.2 Collection and indexes

`app/services/vectorstore.py:188-252`:

```python
            vectors_config={
                "dense": models.VectorParams(
                    size=settings.dense_dim, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
```

| Item | Value |
| --- | --- |
| Collection name | `COLLECTION_NAME`, default `careos_medical_records` |
| Dense vector | named `dense`, size `DENSE_DIM` (384), `Distance.COSINE` |
| Sparse vector | named `bm25`, `Modifier.IDF` |
| Keyword indexes | `patient_id`, `document_id`, `parent_id`, `doc_type`, `version` (`KEYWORD`, lines 223-229) |
| Date index | `doc_date` (`DATETIME`, lines 231-239); fallback `doc_date_int` (`INTEGER`, lines 244-249) |

### 5.3 Point identity and vectors

`app/services/vectorstore.py:64-85`:

```python
POINT_ID_NAMESPACE = uuid.UUID("5b6c1e2a-9d3f-4c8b-a7e1-2f4d6a8b0c9e")
...
    return str(uuid.uuid5(POINT_ID_NAMESPACE, f"{document_id}:{version}:{child_index}"))
```

`build_point` (`app/services/vectorstore.py:260-277`) writes two named vectors:
`"dense"` (list[float]) and `"bm25"` (`models.SparseVector`).

### 5.4 Payload (exact keys)

`app/services/ingest_pipeline.py:193-204`:

```python
                payload = {
                    "patient_id": request.patient_id,
                    "document_id": request.document_id,
                    "parent_id": child.parent_id,
                    "doc_type": doc_type,
                    "doc_date": doc_date,
                    "child_text": child.child_text,
                    "raw_snippet": child.raw_snippet,
                    "parent_text": child.parent_text,
                    "version": version,
                    "child_index": child.child_index,
                }
```

Ten keys. `version` and `child_index` are the two documented extras beyond the
plan's Section-6.2 eight (`app/services/vectorstore.py:8-12`).

### 5.5 Filtering and search

`patient_filter` (`app/services/vectorstore.py:88-114`) is mandatory on every
operation and raises `400` without a non-empty `patient_id`:

```python
    must: list[Any] = [
        models.FieldCondition(key="patient_id", match=models.MatchValue(value=patient_id))
    ]
    if doc_type:
        must.append(
            models.FieldCondition(key="doc_type", match=models.MatchValue(value=doc_type))
        )
    flt = models.Filter(must=must)
    if date_from:
        flt.must.append(
            models.FieldCondition(
                key="doc_date", range=models.DatetimeRange(gte=date_from)
            )
        )
```

| Function | Line | Mechanism |
| --- | --- | --- |
| `search_dense` | 376 | `query_points(using="dense")`, limit `WIDE_K` |
| `search_sparse` | 400 | `query_points(using="bm25")` |
| `hybrid_search` | 424 | two `Prefetch` branches + `FusionQuery(Fusion.RRF)`; the filter is applied to **both prefetches and the outer query** |
| `search_by_date` | 457 | `scroll` with `order_by=OrderBy(key="doc_date")` |
| `scroll_document` | 339 | `patient_filter` + `document_id` |
| `count_for_patient` | 363 | `count` with `patient_filter` |

`hybrid_search` (`app/services/vectorstore.py:442-453`) verbatim:

```python
    result = _call(
        c.query_points,
        collection_name=_collection_name(collection_name),
        prefetch=[
            models.Prefetch(query=dense_vector, using="dense", limit=k, filter=flt),
            models.Prefetch(query=sparse_vector, using="bm25", limit=k, filter=flt),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=flt,
        limit=k,
        with_payload=True,
    )
```

**Retries:** only transient transport/timeout errors are retried
(`app/services/vectorstore.py:34-39`), exponential backoff capped at 4 s, then
`DependencyUnavailable` → `503` (`app/services/vectorstore.py:167-181`).

**Recency / ordering** happens **outside** Qdrant, in `retriever.py` (§3.3):
`search_by_date` is only used for the summary's record collection.

---

## 6. Deletion & Update (Sync) Logic

### 6.1 There is no HTTP deletion

No route calls a delete function. Confirmed by grep: `delete_document` has one
production caller (`app/services/ingest_pipeline.py:168`); `delete_patient` has
**no production caller at all** (only `scripts/verify_phase_1.py:255`).

### 6.2 Versioned replacement on re-ingest

`app/services/ingest_pipeline.py:214-221`:

```python
            # New version in FIRST, then remove the old ones (P12).
            ups(points, collection_name=collection_name, client=client)
            dele(
                request.document_id,
                keep_version=version,
                collection_name=collection_name,
                client=client,
            )
```

`delete_document` (`app/services/vectorstore.py:295-323`) filters on
`document_id` and, when `keep_version` is given, excludes that version:

```python
    flt = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id", match=models.MatchValue(value=document_id)
            )
        ]
    )
    if keep_version is not None:
        flt.must_not = [
            models.FieldCondition(
                key="version", match=models.MatchValue(value=keep_version)
            )
        ]
```

Ordering matters: new points are written before old ones are deleted, so a failed
delete leaves duplicates (never an empty document).

### 6.3 Patient-wide deletion

`delete_patient` (`app/services/vectorstore.py:326-336`) deletes by
`patient_filter(patient_id)`. It is callable but **unreachable from the API** —
a patient erasure requires direct code access. No manifest cleanup accompanies it.

### 6.4 Manifest on update/delete

- Re-ingest: `create_processing` resets the same `document_id` row (upsert on the
  primary key) — `app/db/manifest.py:49-64`.
- Delete: **no manifest change**. There is no `deleted` status; the row keeps its
  last `indexed`/`failed` value. The `status` column documents only
  `processing | indexed | failed` (`app/db/models.py:24-25`).

---

## 7. Manifest / State Tracking Store

### 7.1 Storage

SQLite via SQLAlchemy, `DB_URL` (default `sqlite:///./rag_manifest.db`).
Engine built lazily and cached (`app/db/__init__.py:21-37`), with
`check_same_thread=False` for SQLite because background tasks run in worker
threads. Tables are created with `Base.metadata.create_all(_engine)`; the only
migration is an additive `ALTER TABLE documents ADD COLUMN dense_dim`
(`app/db/__init__.py:40-52`).

### 7.2 Table `documents`

`app/db/models.py:19-43`:

| Column | Type | Notes |
| --- | --- | --- |
| `document_id` | `String(128)` | **primary key** |
| `patient_id` | `String(128)` | indexed |
| `status` | `String(16)` | indexed; `processing \| indexed \| failed` |
| `version` | `String(64)` | uuid4 hex of the last job |
| `child_count` | `Integer` | default 0 |
| `doc_type` | `String(32)` | |
| `doc_date` | `String(10)` | nullable |
| `date_source` | `String(24)` | `user\|ocr\|text\|text_ambiguous\|upload\|consultation\|approval\|approval_time` |
| `upload_date` | `String(40)` | |
| `source` | `String(16)` | `ocr \| session_agent` |
| `dense_model` | `String(128)` | nullable |
| `sparse_model` | `String(128)` | nullable |
| `dense_dim` | `Integer` | nullable |
| `error_code` | `String(64)` | nullable, short code only |
| `updated_at` | `DateTime` | `utcnow_naive()` |

No document text is ever stored (`app/db/models.py:1-2`).

### 7.3 Read/write functions

| Function | Line | Purpose |
| --- | --- | --- |
| `create_processing` | `manifest.py:36` | insert/reset row to `processing` |
| `claim_processing` | `manifest.py:67` | re-assert inside the per-document lock |
| `mark_indexed` | `manifest.py:96` | `indexed` + child_count + model signature |
| `update_models` | `manifest.py:125` | re-index model signature |
| `indexed_model_rows` | `manifest.py:143` | model signatures for the guard |
| `mark_failed` | `manifest.py:165` | `failed` + `error_code` |
| `get_document` | `manifest.py:175` | single row |
| `recover_stuck` | `manifest.py:180` | startup: stale `processing` → `failed` |

All writes take a process-wide `threading.Lock` (`app/db/manifest.py:20`).

### 7.4 Job state machine

`app/services/ingest_pipeline.py:149-247`: `create_processing` (API thread) →
`claim_processing` (inside `_doc_lock`, background) → chunk → embed → upsert →
delete-others → `mark_indexed`. Any exception → `mark_failed` with
`exc.code` (if `ApiError`) or `"ingest_failed"`. `process_document` **never
raises** (`app/services/ingest_pipeline.py:163-165`).

---

## 8. Missing Pieces & TODOs

No `TODO`/`FIXME`/`XXX`/`NotImplementedError` markers exist in `app/`
(`grep -rn "TODO\|FIXME\|XXX\|HACK\|NotImplemented" app/ --include=*.py` returns
only the unused `not_implemented` error factory). The gaps below are structural,
not annotated.

**G1 — No deletion API.** `delete_patient` (`app/services/vectorstore.py:326`)
and `delete_document` (`:295`) are unreachable over HTTP. A patient erasure or a
"remove this document" request cannot be served by the API. There is also no
`deleted` manifest state (§6.4).

**G2 — `doc_date_int` fallback is a dead path.** `ensure_collection` creates an
`INTEGER` index named `doc_date_int` when the server rejects the `DATETIME` index
(`app/services/vectorstore.py:242-250`), but **nothing ever writes a
`doc_date_int` payload key** (`grep -rn "doc_date_int" app/` matches only the
index creation), and every date filter/sort still uses `doc_date`
(`app/services/vectorstore.py:108-113`, `:478-481`). If the fallback ever
triggers, date filtering and `latest`/`trend` ordering break silently.

**G3 — Dead code.** `_error_response` (`app/api/routes.py:48-49`) has no caller;
`not_implemented` (`app/schemas/errors.py:56-59`) is never raised.

**G4 — Ingest can "succeed" without a collection.** When
`EMBED_WARMUP_ON_STARTUP=false`, `ensure_collection` is never called
(`app/main.py:68-84`), so `/rag/ingest` returns `202` and the background job
fails with `mark_failed`. The client sees success; only the manifest shows the
failure. Reproduced during the Agent-1 contract test.

**G5 — The shared Qdrant client is never closed.** `reset_client()`
(`app/services/vectorstore.py:141-147`) is defined but not called from
`_lifespan`, which has no shutdown branch after `yield`
(`app/main.py:106`).

**G6 — OpenAPI contradicts runtime.** The generated schema documents `200` and
`422` for `/rag/ingest` (which returns `202`/`400`) and declares empty response
schemas for all three `/rag/*` routes, because the handlers return `JSONResponse`
without `response_model`.

**G7 — Re-ingest leaves orphans on delete failure.** The new version is written
before the old one is deleted (`app/services/ingest_pipeline.py:214-221`); if
`delete_document` fails, both versions stay searchable and the manifest still
says `indexed`.

**G8 — `scroll_document` is capped at 1000 points.** No pagination
(`app/services/vectorstore.py:344-360`); a document with more than 1000 children
would be silently truncated for callers that use it.

**G9 — Rate limiting is per process.** `RateLimiter` state lives in a dict
(`app/api/ratelimit.py:27`); horizontal scaling multiplies the effective limit.

**G10 — Manifest migration is SQLite-only and additive.** `_ensure_sqlite_columns`
returns early for non-SQLite URLs (`app/db/__init__.py:47-48`); PostgreSQL would
need a real migration (acknowledged in the docstring, `:44-46`).

**G11 — No retry of `failed` documents.** `mark_failed` records the code, and
`recover_stuck` only handles stale `processing` rows. Nothing re-queues a
`failed` document; the Backend must re-send it.

**G12 — Summary placeholder sections.** `_clean_body`
(`app/services/patient_summary.py:212-217`) removes a plain `None documented.`
line **before** stripping bullets, so a bulleted `- None documented.` survives and
the section is returned with that literal text. Verified by execution.

**G13 — `patient_id` ownership is never verified.** By design (the Backend is the
gateway), but worth stating: every endpoint trusts `patient_id` as given
(`app/api/deps.py`).

---

## Appendix A — One request, end to end

```text
POST /rag/ingest
  middleware: X-Request-ID, timing                       app/main.py:133
  require_api_key -> 401 if wrong                        app/api/deps.py
  require_rate_limit -> 429 + Retry-After                app/api/ratelimit.py
  require_model_ready -> 503 model_mismatch              app/api/deps.py
  IngestRequest validation -> 400 (never 422)            app/schemas/contract.py:89
  _primary_text size check -> 413                        app/api/routes.py:82
  resolve_doc_type                                       app/services/resolver.py:42
  resolve_doc_date                                       app/services/resolver.py:126
  manifest.create_processing (sync, SQLite)              app/db/manifest.py:36
  BackgroundTasks.add_task(process_document)             app/api/routes.py:115
  audit record (zero PII)                                app/services/audit.py
  -> 202 {"document_id","status"}                        app/api/routes.py:133

background job (same process, after the response)
  _doc_lock(document_id)                                 app/services/ingest_pipeline.py:43
  manifest.claim_processing                              app/db/manifest.py:67
  chunk_document -> list[Child]                          app/services/chunking/__init__.py:44
  embed_children -> dense + bm25                         app/services/embedder.py:152
  build_point (uuid5 id, 2 named vectors, 10 payload keys) app/services/vectorstore.py:260
  upsert(wait=True)                                      app/services/vectorstore.py:280
  delete_document(keep_version=version)                  app/services/vectorstore.py:295
  mark_indexed(child_count, model signature)             app/db/manifest.py:96
```
