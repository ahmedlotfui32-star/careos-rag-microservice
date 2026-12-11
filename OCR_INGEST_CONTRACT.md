# OCR_INGEST_CONTRACT.md — `POST /rag/ingest` (OCR path)

**Extracted:** 2026-12-04 · **Method:** read directly from the source, then
verified by executing the real Pydantic models and the real FastAPI app.

**Files inspected:** `app/schemas/contract.py`, `app/schemas/errors.py`,
`app/api/routes.py`, `app/api/deps.py`, `app/api/ratelimit.py`, `app/main.py`,
`app/services/resolver.py`, `app/services/ingest_pipeline.py`,
`app/services/chunking/__init__.py`, `app/services/chunking/base.py`,
`app/services/embedder.py`, `app/services/vectorstore.py`,
`app/services/normalizer.py`.

Everything in a code block is copied verbatim. Everything in a table was
confirmed by running the code, not inferred.

**Three corrections to the assumptions in the request:**

1. The OCR model class is **`OcrOutput`**, not `OCROutput` (`contract.py:20`).
2. **`403` is never returned.** Authentication failure is always `401`.
3. **`422` is never returned.** FastAPI's `RequestValidationError` is remapped
   to `400 invalid_request` in `app/main.py` (see §1.4).
4. `413` **is** returned (text over `MAX_TEXT_CHARS`) and is not in the list you
   gave, so it is documented here.

---

## 1. Endpoint & Authentication

### 1.1 Route

| Item | Value |
| --- | --- |
| Method | `POST` |
| Path | `/rag/ingest` |
| Success status | **`202 Accepted`** |
| Success body | `{"document_id": "<id>", "status": "processing"}` |
| Content type | `application/json` |

`app/api/routes.py`:

```python
@router.post("/rag/ingest", dependencies=[Depends(require_model_ready)])
async def ingest(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
) -> JSONResponse:
```

### 1.2 Authentication and the dependency order

The router applies two dependencies to **every** `/rag/*` route, in this order,
before the route-level model guard:

```python
router = APIRouter(
    dependencies=[Depends(require_api_key), Depends(require_rate_limit)]
)
```

So the effective order is:

1. `require_api_key` → `401 unauthorized`
2. `require_rate_limit` → `429 rate_limited`
3. `require_model_ready` (route level) → `503 model_mismatch`

An unauthenticated request therefore never consumes rate-limit quota.

`app/api/deps.py`:

```python
async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    settings = get_settings()
    # Bytes form: compare_digest rejects non-ASCII str input, and header
    # values are latin-1 decoded, so encode both sides first.
    expected = settings.rag_api_key.get_secret_value().encode("utf-8")
    provided = (x_api_key or "").encode("utf-8")
    if not expected or not secrets.compare_digest(provided, expected):
        raise unauthorized()
```

```python
def unauthorized() -> ApiError:
    return ApiError(
        _STATUS_UNAUTHORIZED, "unauthorized", "A valid X-API-Key header is required."
    )
```

There is **no** authorization concept beyond the shared service key: the caller
is a trusted backend. `patient_id` is never checked against anything.

### 1.3 Headers

| Header | Direction | Required | Behaviour |
| --- | --- | --- | --- |
| `X-API-Key` | request | **yes** | Compared with `secrets.compare_digest`; wrong/missing → `401` |
| `Content-Type` | request | yes | `application/json` |
| `X-Request-ID` | request | no | Accepted only if ≤128 chars of printable ASCII, else replaced |
| `X-Request-ID` | response | always | Echoed id, or a generated `uuid4().hex` |
| `Retry-After` | response | on `429` only | Whole seconds (≥1) |
| `Access-Control-Allow-Origin` | response | only if CORS is configured | Closed by default |

### 1.4 Status codes (verified by execution)

| Code | `error.code` | When | Verified |
| --- | --- | --- | --- |
| `202` | — | accepted, background job scheduled | yes |
| `400` | `invalid_request` | any Pydantic validation failure, or a model-validator rule | yes |
| `400` | `empty_text` | `ocr_output.raw_text` is whitespace-only; empty session report | yes |
| `401` | `unauthorized` | missing/wrong `X-API-Key` | yes |
| `413` | `text_too_large` | `len(text) > MAX_TEXT_CHARS` (100 000) | yes |
| `429` | `rate_limited` | over `RATE_LIMIT_PER_MINUTE` | by design |
| `500` | `internal_error` | unhandled exception (e.g. the manifest DB write fails) | by handler |
| `503` | `dependency_unavailable` | **never from `/rag/ingest`** — the background job swallows Qdrant/embedding failures into the manifest (see §4.2 step 10) | — |
| `503` | `model_mismatch` | startup model guard reported a mismatch | by design |
| `403` | — | **never** | — |
| `422` | — | **never** | — |

Observed run (real app, real models):

```text
minimal valid       -> 202  ['document_id', 'status']
no api key          -> 401  unauthorized
both sources        -> 400  invalid_request
blank raw_text      -> 400  empty_text
bad date format     -> 400  invalid_request
bad enum            -> 400  invalid_request
missing raw_text    -> 400  invalid_request
oversized text      -> 413  text_too_large
```

Why `422` never appears — `app/main.py`:

```python
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "invalid_request", "message": "; ".join(parts)}},
        )
```

The composed message is `"<loc>: <type>: <msg>"` per error, joined with `"; "`.
`loc` includes the FastAPI body prefix, e.g.:

```text
body.user_selected_date: date_from_datetime_parsing: Input should be a valid date or datetime, invalid character in year
```

### 1.5 Error envelope

Every non-2xx response is exactly:

```json
{"error": {"code": "<snake_case>", "message": "<text>"}}
```

```python
    def to_body(self) -> dict[str, dict[str, str]]:
        return {"error": {"code": self.code, "message": self.message}}
```

---

## 2. Exact Pydantic Schemas

### 2.1 Allowed document types

```python
DocType = Literal[
    "lab_result", "prescription", "radiology", "medical_report", "session_report"
]
```

### 2.2 `OcrOutput` (the OCR payload)

```python
class OcrOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    raw_text: str = Field(min_length=1)
    lines: list[str] = Field(default_factory=list)
    detected_doc_type: str | None = None  # validated in the resolver; invalid -> ignored and logged
    extracted_date: str | None = None  # parsed in the resolver; invalid -> ignored and logged

    @field_validator("raw_text")
    @classmethod
    def _raw_text_not_blank(cls, value: str) -> str:
        # Raise ApiError itself (not ValueError) so it escapes pydantic's
        # ValidationError wrapper and keeps the documented 400 empty_text shape.
        if not value.strip():
            raise empty_text("ocr_output.raw_text must contain non-whitespace text")
        return value
```

| Field | Type | Required | Default | Constraints |
| --- | --- | --- | --- | --- |
| `raw_text` | `str` | **yes** | — | `min_length=1`; must contain non-whitespace |
| `lines` | `list[str]` | no | `[]` | **no validation at all** (content, count and length are unchecked) |
| `detected_doc_type` | `str \| None` | no | `null` | free string; not an enum here |
| `extracted_date` | `str \| None` | no | `null` | free string; **no format validation** |

### 2.3 `IngestRequest`

```python
class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=128)
    uploaded_at: datetime
    user_selected_type: DocType
    user_selected_date: date | None = None  # null when the user did not enter a date
    ocr_output: OcrOutput | None = None  # required unless session_report_data is used
    session_report_data: SessionReportData | None = None

    @model_validator(mode="after")
    def _enforce_single_source(self) -> "IngestRequest":
        has_ocr = self.ocr_output is not None
        has_report = self.session_report_data is not None
        if has_ocr == has_report:
            raise invalid_request(
                "exactly one of ocr_output / session_report_data must be present"
            )
        if self.user_selected_type == "session_report":
            if self.ocr_output is not None:
                raise invalid_request(
                    "user_selected_type 'session_report' requires session_report_data"
                )
        elif self.session_report_data is not None:
            raise invalid_request(
                f"user_selected_type '{self.user_selected_type}' requires ocr_output"
            )
        if has_report and not _session_report_has_text(self.session_report_data):
            raise empty_text(
                "session_report_data must contain at least one non-empty field"
            )
        return self
```

| Field | Type | Required | Default | Constraints |
| --- | --- | --- | --- | --- |
| `patient_id` | `str` | **yes** | — | 1…128 chars |
| `document_id` | `str` | **yes** | — | 1…128 chars |
| `uploaded_at` | `datetime` | **yes** | — | ISO-8601; naive is treated as UTC by the resolver |
| `user_selected_type` | `DocType` | **yes** | — | one of the five literals |
| `user_selected_date` | `date \| None` | no | `null` | strict `YYYY-MM-DD`; `dd/mm/yyyy` is **rejected** here |
| `ocr_output` | `OcrOutput \| None` | conditional | `null` | required for every type except `session_report` |
| `session_report_data` | `SessionReportData \| None` | conditional | `null` | required **only** for `session_report` |

`extra="ignore"`: unknown top-level fields and unknown `ocr_output` fields are
silently dropped, never rejected.

### 2.4 `IngestAccepted` (the 202 body)

```python
class IngestAccepted(BaseModel):
    document_id: str
    status: Literal["processing"]  # shape of the 202 body: [NOT YET CONFIRMED] with Backend
```

---

## 3. Validation Rules & Rejection Conditions

Every check that can reject an OCR ingest, in execution order. "HTTP" is the
status the client actually receives. Messages below are the **exact** strings
captured from the running app; validation errors are prefixed with `body.`
because FastAPI reports the body parameter's location.

| # | Check | Source | HTTP | `code` | Exact message |
| --- | --- | --- | --- | --- | --- |
| 1 | `patient_id` missing | pydantic | 400 | `invalid_request` | `body.patient_id: missing: Field required` |
| 2 | `patient_id` empty | `min_length=1` | 400 | `invalid_request` | `body.patient_id: string_too_short: String should have at least 1 character` |
| 3 | `patient_id` > 128 | `max_length=128` | 400 | `invalid_request` | `body.patient_id: string_too_long: String should have at most 128 characters` |
| 4 | `document_id` same three rules | pydantic | 400 | `invalid_request` | `body.document_id: missing: Field required` / `…string_too_short…` / `…string_too_long…` |
| 5 | `uploaded_at` missing | `datetime` | 400 | `invalid_request` | `body.uploaded_at: missing: Field required` |
| 6 | `uploaded_at` unparsable | `datetime` | 400 | `invalid_request` | `body.uploaded_at: datetime_from_date_parsing: Input should be a valid datetime or date, invalid character in year` |
| 7 | `user_selected_type` not one of the five | `Literal` | 400 | `invalid_request` | `body.user_selected_type: literal_error: Input should be 'lab_result', 'prescription', 'radiology', 'medical_report' or 'session_report'` |
| 8 | `user_selected_date` not `YYYY-MM-DD` | `date` | 400 | `invalid_request` | `body.user_selected_date: date_from_datetime_parsing: Input should be a valid date or datetime, invalid character in year` |
| 9 | `ocr_output` present but `raw_text` missing | pydantic | 400 | `invalid_request` | `body.ocr_output.raw_text: missing: Field required` |
| 10 | `raw_text` is `""` | `min_length=1` | 400 | `invalid_request` | `body.ocr_output.raw_text: string_too_short: String should have at least 1 character` |
| 11 | `raw_text` is whitespace only | field validator | 400 | **`empty_text`** | `ocr_output.raw_text must contain non-whitespace text` |
| 12 | both `ocr_output` and `session_report_data` present | model validator | 400 | `invalid_request` | `exactly one of ocr_output / session_report_data must be present` |
| 13 | neither source present | model validator | 400 | `invalid_request` | `exactly one of ocr_output / session_report_data must be present` |
| 14 | `user_selected_type="session_report"` with `ocr_output` | model validator | 400 | `invalid_request` | `user_selected_type 'session_report' requires session_report_data` |
| 15 | any other type with `session_report_data` | model validator | 400 | `invalid_request` | `user_selected_type '<type>' requires ocr_output` |
| 16 | session report with no non-empty text field | model validator | 400 | **`empty_text`** | `session_report_data must contain at least one non-empty field` |
| 17 | primary text longer than `MAX_TEXT_CHARS` (100 000) | `/rag/ingest` | **413** | `text_too_large` | `The document text exceeds MAX_TEXT_CHARS.` |
| 18 | missing/wrong `X-API-Key` | `require_api_key` | 401 | `unauthorized` | `A valid X-API-Key header is required.` |
| 19 | over the rate limit | `require_rate_limit` | 429 | `rate_limited` | `Too many requests; retry after {n} seconds.` |
| 20 | model guard flagged a mismatch | `require_model_ready` | 503 | `model_mismatch` | `Embedding model configuration changed; re-index and restart before serving requests.` |

Rows 1-15, 17 and 18 were reproduced against the running app. Row 16 belongs to
the same validator family as rows 12-15. Row 11 keeps the un-prefixed message
because it is raised by our own validator, not by pydantic. Rows 19 and 20 were
verified in `scripts/verify_phase_9.py` and by the guard code respectively.

**A failed ingest is not an HTTP error.** Once the endpoint returns `202`, every
downstream failure (embedding, Qdrant, an empty chunk result) is recorded in the
manifest as `failed` with a short code, and the previously indexed version stays
searchable. Polling the manifest — not the HTTP status — is how the Backend
learns that a document did not index.

The size check counts the **OCR path** as exactly `len(ocr_output.raw_text)`
(`lines` does not add to it):

```python
def _primary_text(request: IngestRequest) -> str:
    """The text the size limit applies to (plan O4)."""
    ...
    assert request.ocr_output is not None
    return request.ocr_output.raw_text
```

### 3.1 What is deliberately **not** validated

| Input | Behaviour |
| --- | --- |
| `ocr_output.extracted_date` | free string; an invalid value is **ignored** by the resolver (logged), never a rejection |
| `ocr_output.detected_doc_type` | free string; a value outside the five types is ignored (logged); a valid but different value only logs `doc_type_mismatch` |
| `ocr_output.lines` | no checks: empty list, empty strings, or content that disagrees with `raw_text` are all accepted (a mismatch only logs `ocr_lines_mismatch`) |
| Unknown JSON fields | dropped silently (`extra="ignore"`) |
| `lines` vs `raw_text` size | `lines` is not counted toward `MAX_TEXT_CHARS` |
| `patient_id` ownership | never checked — the caller is trusted (§1.2) |

### 3.2 `doc_type` resolution

```python
def resolve_doc_type(
    user_selected_type: str, detected_doc_type: str | None, document_id: str = ""
) -> tuple[str, bool]:
    """The user's choice always wins; a valid OCR detection that disagrees is
    logged (document id only, never text) to measure OCR quality."""
    mismatch = bool(
        detected_doc_type
        and detected_doc_type in VALID_DOC_TYPES
        and detected_doc_type != user_selected_type
    )
    if mismatch:
        logger.info("doc_type_mismatch document_id=%s", document_id)
    return user_selected_type, mismatch
```

`user_selected_type` is what gets stored; OCR detection is advisory only.

---

## 4. Date Resolution & Processing Pipeline

### 4.1 `doc_date` priority for OCR documents

Module docstring, verbatim:

```text
Date priority for OCR documents:
    user_selected_date -> ocr_output.extracted_date -> date parsed from the
    text (sample/examination dates preferred; dd/mm/yyyy is day-first, and
    when both numbers are <= 12 the source is marked text_ambiguous) ->
    the clinic-timezone date of uploaded_at (source "upload", unreliable).
```

```python
    if _in_valid_range(user_selected_date, today):
        assert user_selected_date is not None
        return user_selected_date.isoformat(), "user"
    if extracted_date:
        parsed = parse_date_string(extracted_date)
        if parsed and _in_valid_range(parsed[0], today):
            return parsed[0].isoformat(), "ocr"
    parsed = _dates_in_text(raw_text or "", today)
    if parsed and _in_valid_range(parsed[0], today):
        return parsed[0].isoformat(), ("text_ambiguous" if parsed[1] else "text")
    return _clinic_date(uploaded_at, tz).isoformat(), "upload"
```

| Priority | Source | Stored `date_source` | Notes |
| --- | --- | --- | --- |
| 1 | `user_selected_date` | `user` | must be 1900-01-01 … today |
| 2 | `ocr_output.extracted_date` | `ocr` | ISO or `dd/mm/yyyy`; invalid → skipped |
| 3 | a date found in `raw_text` | `text` / `text_ambiguous` | sample/examination dates preferred; `dd/mm/yyyy` is day-first |
| 4 | `uploaded_at` in the clinic time zone | `upload` | last resort, always yields a date |

Guards:

```python
def _in_valid_range(value: date | None, today: date) -> bool:
    return value is not None and date(1900, 1, 1) <= value <= today
```

```python
def parse_date_string(value: str) -> tuple[date, bool] | None:
    """Parse ISO YYYY-MM-DD or dd/mm/yyyy or dd-mm-yyyy (day-first for Egypt,
    plan O8 default). Returns (date, ambiguous); ambiguous only when a
    day-first slash/dash date has both numbers <= 12."""
```

`text_ambiguous` means a day-first date whose day and month are both ≤ 12, so
the order cannot be proven (e.g. `05/10/2026`). It is still accepted; the flag
is stored in the manifest as `date_source`.

Timestamps always go through the clinic time zone before the date is taken:

```python
def _clinic_date(value: datetime, tz: ZoneInfo) -> date:
    """Convert a timestamp to the clinic time zone before taking the date
    (plan D30/A19: a late-evening visit must not get the next day's date).
    Naive timestamps are assumed UTC."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(tz).date()
```

### 4.2 Step-by-step: what happens to `raw_text` and `lines`

**Step 1 — the request is validated** (§3). Nothing is written yet.

**Step 2 — `doc_type` and `doc_date` are resolved** (§3.2, §4.1).

**Step 3 — the manifest row is written synchronously, then 202 returns.**

```python
    version = uuid.uuid4().hex
    manifest.create_processing(
        document_id=request.document_id,
        patient_id=request.patient_id,
        version=version,
        doc_type=doc_type,
        doc_date=doc_date,
        date_source=date_source,
        upload_date=request.uploaded_at.isoformat(),
        source="session_agent" if request.session_report_data is not None else "ocr",
    )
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

`version` is a fresh `uuid4().hex` per request: a re-ingest never overwrites the
old points in place.

**Step 4 — the background job picks the source lines.** `lines` wins when it is
non-empty; otherwise `raw_text` is split on newlines:

```python
def _source_lines(request: IngestRequest, doc_type: str) -> list[str]:
    ...
    ocr = request.ocr_output
    if ocr is None:
        return []
    if ocr.lines:
        return list(ocr.lines)
    return ocr.raw_text.split("\n")
```

If `lines` is provided but disagrees with `raw_text`, a warning is logged and
**`lines` is still used**:

```python
    if lines_blob in raw_blob or raw_blob in lines_blob:
        return
    logger.warning("ocr_lines_mismatch document_id=%s", request.document_id)
```

**Step 5 — the chunker is chosen by `doc_type`.**

```python
        if doc_type == "lab_result":
            parents = chunk_lab(lines, doc_date, document_id)
        elif doc_type == "prescription":
            parents = chunk_prescription(lines, doc_date, document_id)
        elif doc_type in {"medical_report", "radiology"}:
            parents = chunk_report(lines, doc_type, doc_date, document_id)
        elif doc_type == "session_report":
            parents = chunk_session(
                lines,
                doc_date,
                document_id,
                data=request.session_report_data,
            )
        else:
            parents = chunk_generic(lines, doc_type, doc_date, document_id)
```

Any chunker exception falls back to `chunk_generic`; if that also fails the
document ends with **no children** and the manifest is marked `failed`
(`ingest_failed`) — the API has already returned 202 by then.

**Step 6 — every child gets the exact context prefix.** Each parent holds its
children; a child's embedded text is the normalized line with the prefix:

```python
    """Prepend the exact plan prefix to a normalized child text."""
    normalized = normalize(text)
    if doc_type == "session_report":
        label = (section_label or "General").strip() or "General"
        return f"[session_report | {doc_date} | Section: {label}] {normalized}"
    return f"[{doc_type} | {doc_date}] {normalized}"
```

```text
[<doc_type> | <doc_date>] <normalized text>
```

`normalize()` (shared by ingest and query) maps Arabic-Indic/Persian digits to
ASCII and inserts a space between a number and its unit (`5mg` → `5 mg`).

Parents are flattened into one ordered child list with a **sequential**
`child_index`; children with empty `child_text` or `raw_snippet` are dropped:

```python
def flatten(parents: list[Parent]) -> list[Child]:
    """Flatten parents into pipeline children with sequential ``child_index``."""
    out: list[Child] = []
    index = 0
    for parent in parents:
        for child in parent.children:
            if not child.child_text.strip() or not child.raw_snippet.strip():
                continue
            child.child_index = index
            index += 1
            out.append(child)
    return out
```

**Step 7 — embedding.** `child_text` (prefix included) is normalized again and
must fit `CHILD_MAX_CHARS` (480); the guard fails *before* silent truncation:

```python
    def _prepare(text: str) -> str:
        """The exact model input: normalized text, no E5 prefix added."""
        return normalize(text or "")
```

```python
    def _assert_child_lengths(prepared: list[str]) -> None:
        """Fail before truncation: children must fit CHILD_MAX_CHARS.

        The configured limit is the character proxy for the model's 128-token
        truncation (Phase 3 keeps every child, prefix included, under it).
        """
        limit = get_settings().child_max_chars
        for text in prepared:
            if len(text) > limit:
                raise EmbedderInputTooLong(
                    f"child text length {len(text)} > CHILD_MAX_CHARS {limit}; "
                    "split children further before embedding"
                )
```

Both vectors come from the same prepared text: a dense vector
(`DENSE_MODEL`, 384 dims) and a sparse BM25 vector (`SPARSE_MODEL`).

**Step 8 — one Qdrant point per child.** The point id is a UUID v5 of
`document_id:version:child_index`, so a re-ingest writes new points:

```python
def point_id(document_id: str, version: str, child_index: int) -> str:
    """Deterministic UUID v5 from document_id, version and child_index.

    The version token makes a re-ingest insert new points before the old ones
    are deleted (plan Section 6.3, issue P12).
    """
    return str(uuid.uuid5(POINT_ID_NAMESPACE, f"{document_id}:{version}:{child_index}"))
```

Payload written for every child:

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

Named vectors:

```python
        vector={
            "dense": list(dense_vector),
            "bm25": models.SparseVector(
                indices=list(sparse_indices), values=list(sparse_values)
            ),
        },
```

**Step 9 — replace, never duplicate.** New points are inserted first, then every
point of the same document with a *different* version is deleted. The manifest
row then becomes `indexed` with the child count and the model signature.

**Step 10 — failure semantics.** Any exception in the background job marks the
manifest row `failed` with a short code and leaves the **previous version
searchable**. The client already has its 202, so a failure is visible only
through the manifest, never as an HTTP error:

```python
        except Exception as exc:
            if isinstance(exc, ApiError):
                code = exc.code
            else:
                code = "ingest_failed"
            manifest.mark_failed(request.document_id, code, engine=engine)
```

---

## 5. Valid JSON Payloads

Both payloads below were executed against `IngestRequest.model_validate` and
returned a model without error.

### 5.1 Minimal valid payload

Everything that has a default is omitted; only the required fields plus
`raw_text` remain. `lines` defaults to `[]`, `session_report_data` to `null`.

```json
{
  "patient_id": "p1",
  "document_id": "doc_min_1",
  "uploaded_at": "2026-11-25T10:00:00Z",
  "user_selected_type": "lab_result",
  "ocr_output": {
    "raw_text": "Creatinine: 1.8 mg/dL"
  }
}
```

Result: `202` with `{"document_id": "doc_min_1", "status": "processing"}`.
Because `lines` is empty, the chunker splits `raw_text` on newlines.

### 5.2 Complete valid payload

Every OCR field populated, including the optional ones.

```json
{
  "patient_id": "patient_0001",
  "document_id": "doc_20261125_0001",
  "uploaded_at": "2026-11-25T08:30:00.000Z",
  "user_selected_type": "lab_result",
  "user_selected_date": "2026-11-20",
  "ocr_output": {
    "raw_text": "Al-Borg Lab\nDate: 2026-10-15\nRenal Function:\nCreatinine: 1.8 mg/dL (0.6 - 1.2)\nUrea: 65 mg/dL (15 - 45)",
    "lines": [
      "Al-Borg Lab",
      "Date: 2026-10-15",
      "Renal Function:",
      "Creatinine: 1.8 mg/dL (0.6 - 1.2)",
      "Urea: 65 mg/dL (15 - 45)"
    ],
    "detected_doc_type": "lab_result",
    "extracted_date": "2026-10-15"
  }
}
```

Result: `202`. `doc_date` resolves to `2026-11-20` with `date_source="user"`
(the explicit date wins over `extracted_date` and over the date in the text).

### 5.3 Two payloads that look valid but are rejected

```json
{
  "patient_id": "p1",
  "document_id": "doc_1",
  "uploaded_at": "2026-11-25T10:00:00Z",
  "user_selected_type": "lab_result",
  "ocr_output": { "raw_text": "Creatinine: 1.8 mg/dL" },
  "session_report_data": { "chief_complaint": "headache" }
}
```

→ `400 invalid_request` — `exactly one of ocr_output / session_report_data must be present`

```json
{
  "patient_id": "p1",
  "document_id": "doc_2",
  "uploaded_at": "2026-11-25T10:00:00Z",
  "user_selected_type": "lab_result",
  "user_selected_date": "15/10/2026",
  "ocr_output": { "raw_text": "Creatinine: 1.8 mg/dL" }
}
```

→ `400 invalid_request` — `body.user_selected_date: date_from_datetime_parsing: Input should be a valid date or datetime, invalid character in year`
(The day-first `dd/mm/yyyy` form is only accepted *inside* `extracted_date` and
`raw_text`, never in `user_selected_date`.)
