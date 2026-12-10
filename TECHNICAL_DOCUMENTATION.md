# Company Policy Q&A Assistant — Technical Documentation & Engineering Walkthrough

## 1. Scope and implementation summary

This repository is a Python RAG-style question-answering service for 10 fictional company policy documents. It uses section-level document chunks, a scikit-learn TF-IDF retrieval index, an optional Anthropic or OpenAI-compatible LLM, and a FastAPI REST API.

The implementation does **not** use embeddings, a vector database, or PDF extraction. It performs lexical retrieval over Markdown text loaded from disk at application startup. An answer is returned only when a valid citation can be reconstructed from a retrieved chunk.

Verified repository facts:

- 10 policy Markdown files.
- 48 section-level chunks: 4.8 chunks per policy on average.
- 15 official questions in `eval/test_questions.csv`.
- `eval/results.csv` contains a run where 12 questions were answered and 3 were refused.
- 13 tests pass in the project virtual environment (`.venv/Scripts/python.exe -m pytest -q`).
- The default LLM is Anthropic; an OpenAI-compatible adapter is implemented but not verified by repository tests.
- The working API is currently configured to return HTTP 500 for general model or server exceptions. The README's mention of HTTP 502 is not implemented in `app/main.py`.

---

## 2. Technology stack

### Python

- **Purpose:** Main implementation language.
- **Selection:** Used for a compact machine-learning and API stack with a small amount of application code.
- **Role:** Document loading, retrieval, LLM orchestration, Pydantic schemas, and FastAPI application.
- **Communication:** Modules call each other directly; HTTP handles external API communication.
- **Alternatives:** Java/.NET could provide stronger enterprise tooling, but would add framework and dependency overhead for this project size. Node.js could be used for the API, but Python is the stronger fit for scikit-learn and LLM SDKs.

### FastAPI

- **Purpose:** REST API framework.
- **Role:** Defines `/ask`, `/health`, Pydantic request/response validation, CORS, and exception handlers.
- **Communication:** Receives JSON over HTTP and calls `QAService.ask()`.
- **Alternatives:** Flask is simpler but requires more manual response/schema handling. Django REST Framework is heavier and unnecessary for this service.

### Uvicorn

- **Purpose:** ASGI HTTP server.
- **Role:** Runs the FastAPI application with `uvicorn app.main:app --reload`, or through `app/run.py`.
- **Communication:** Accepts HTTP and serves the ASGI app.
- **Alternatives:** Gunicorn with Uvicorn workers is suitable for production process management; Uvicorn alone is adequate for development and a small demo.

### Pydantic

- **Purpose:** Request and response data validation/serialisation.
- **Role:** `AskRequest`, `CitationOut`, and `AskResponse` validate API contracts and convert data into JSON.
- **Communication:** FastAPI validates requests into Pydantic objects before calling application code.
- **Alternatives:** Plain dictionaries or dataclasses have less automatic schema/error support. Pydantic is a natural FastAPI dependency.

### scikit-learn

- **Purpose:** TF-IDF indexing and cosine-similarity retrieval.
- **Role:** `TfidfVectorizer` creates a sparse 48-document matrix and `cosine_similarity` ranks chunks for a question.
- **Communication:** `Retriever` receives chunks from `app.loader`, transforms them, and returns chunk/score tuples to `QAService`.
- **Alternatives:** Embeddings plus FAISS/Qdrant/Pinecone improve semantic matching but require model setup or a hosted service. scikit-learn is zero-model setup and appropriate for this corpus, although it is weak on synonyms and broad paraphrases.

### NumPy and SciPy

- **Purpose:** Numerical and sparse-matrix backing.
- **Role:** Indirect dependencies of scikit-learn; cosine similarity operates on vectorised matrices.
- **Communication:** Internally support TF-IDF retrieval rather than being called by project modules directly.

### Anthropic SDK

- **Purpose:** Anthropic LLM API integration.
- **Role:** `AnthropicClient` sends the system prompt and user message to `messages.create` and joins text blocks.
- **Communication:** `build_llm_from_env()` selects this client when `LLM_PROVIDER=anthropic`.
- **Alternatives:** OpenAI-compatible providers are supported through the same adapter pattern. README states Anthropic is the only tested provider; no repository test exercises a live provider.

### OpenAI Python SDK

- **Purpose:** OpenAI-compatible API integration.
- **Role:** `OpenAICompatibleClient` sends chat messages and extracts `choices[0].message.content`.
- **Communication:** It can target OpenAI or a compatible service through `LLM_BASE_URL`, including local OpenAI-compatible servers.
- **Alternatives:** Direct Anthropic SDK integration is used separately; the OpenAI SDK abstraction was selected to support multiple compatible providers.

### python-dotenv

- **Purpose:** Environment-variable loading.
- **Role:** Loads `.env` values for provider credentials, model, policy path, CORS, and server port.
- **Communication:** `app.main` calls `load_dotenv()`; `app.run` also calls it before starting Uvicorn.
- **Alternatives:** Plain OS environment variables work in deployment. dotenv is convenient for local development.

### pytest

- **Purpose:** Unit and deterministic pipeline testing.
- **Role:** Runs the 13 tests in `tests/test_pipeline.py`.
- **Communication:** Imports application modules and uses `FakeLLM` instead of a real provider.
- **Alternatives:** unittest or pytest with live API mocks. pytest was selected for concise fixtures/assertions and the repository's existing configuration.

### Markdown files

- **Purpose:** Source-policy storage.
- **Role:** The 10 `.md` files are the only knowledge source.
- **Communication:** `load_chunks()` reads them as UTF-8 and turns `##` sections into chunks.
- **Alternatives:** PDFs or databases would require additional extraction and update infrastructure. Markdown was already used and has deterministic section headings.

### Standard Python libraries

- `pathlib`, `re`, `dataclasses`, `json`, `csv`, `os`, `logging`, `urllib`, and `time` support file loading, parsing, API orchestration, evaluation, and scripts.

### Environment and tooling

- **Git/GitHub:** Source control and a public remote are configured at `https://github.com/FUNDRAISAER/policy-qa-assistant.git`.
- **VS Code:** Development and virtual-environment workspace.
- **Windows PowerShell:** Local setup and server/test commands.
- **Virtual environment:** `.venv` is used locally and ignored by Git.

---

## 3. Project architecture

```mermaid
flowchart TD
    C[Client or evaluator] -->|POST /ask JSON| API[FastAPI app.main]
    API -->|AskRequest.question| S[QAService]
    S -->|search question| R[Retriever]
    R -->|TF-IDF query vector| V[In-memory TF-IDF index]
    V -->|Cosine similarity| R
    R -->|Top 10 chunks| S

    L[Policy Markdown files] -->|Startup load| DL[loader.load_chunks]
    DL -->|48 Chunk objects| R

    S -->|System prompt + numbered excerpts| LA[LLM adapter]
    LA -->|Anthropic or OpenAI-compatible API| M[LLM provider]
    M -->|JSON answer| LA
    LA -->|Response text| S

    S -->|Validated citations| API
    API -->|AskResponse JSON| C

    H[health or validation logic] --> API
```

### 3.1 Overall structure

- `app/`: runtime implementation.
- `data/policies/`: policy knowledge source.
- `eval/`: official question file and evaluation-related files.
- `scripts/`: retrieval diagnosis and API evaluation utilities.
- `tests/`: deterministic pipeline tests.
- `README.md`: short setup and design overview.
- `requirements.txt`: pinned Python dependencies.
- `eval/results.csv`: saved 15-question API run.

### 3.2 Startup and document ingestion

1. `load_dotenv()` loads environment variables.
2. `POLICY_DIR` defaults to `data/policies` and can be overridden by `POLICY_DIR`.
3. `get_service()` is cached and called on the first `/ask` request.
4. `load_chunks(POLICY_DIR)` reads every `*.md` file in sorted filename order.
5. UTF-8 is used explicitly for Windows compatibility.
6. `_split_document()` regex-splits on lines beginning `## `.
7. The leading `#` title is found from the header before the first section.
8. Each section becomes a frozen `Chunk` containing source, title, section, searchable text, and exact body.
9. `Retriever` fits the TF-IDF vectorizer once over all chunk text values.
10. The service and index remain in memory until process restart. `lru_cache` prevents rebuilding for later requests.

There is no upload endpoint or runtime document loader. Documents are loaded from local disk only.

### 3.3 Chunking strategy

The chunk unit is one Markdown `##` section.

For a chunk:

- `source`: filename, such as `04_business_travel_policy.md`.
- `title`: document title, such as `Business Travel Policy`.
- `section`: full heading, such as `6. Claims`.
- `text`: title, section heading, and body used for TF-IDF.
- `body`: exact section text used for prompt context and citation matching.
- `doc_id`: source with `.md` removed.
- `section_no`: leading numeric section identifier, but fallback to the full heading if no number exists.

Strengths:

- Keeps rule, conditions, and limits together.
- Produces precise document/section citations.
- Avoids arbitrary splitting in the middle of sentences.

Limitations:

- A section can be long or short with no token-size control.
- Rules spanning several sections may require aggregation across multiple chunks.
- Context outside the section may be missing.
- The section text is still included in Markdown and may contain formatting characters.

### 3.4 Text preprocessing and indexing

`normalise()`:

- Lowercases text.
- Uses regex `[a-z0-9]+` to extract tokens.
- Removes English stop words.
- Removes a final `s` from words longer than three characters when the word does not end in `ss`.

Examples:

- `taxis` becomes `taxi`.
- `claims` becomes `claim`.
- `The` is removed as a stop word.

`TfidfVectorizer` then uses:

- The custom tokenizer.
- Unigrams and bigrams.
- Sublinear term frequency.
- Sparse TF-IDF vectors.
- Cosine similarity against the fitted chunk matrix.

This is lexical and frequency-based retrieval, not semantic embedding retrieval.

### 3.5 Vector-like storage

There is no persisted vector database. The matrix is held in `Retriever.matrix` in memory. It is rebuilt at startup/first service creation. Replacing it with a proper vector database would require a storage abstraction and likely a deployment-side index build or update process.

### 3.6 Retrieval

`Retriever.search(question, k=10)`:

1. Transforms the question into a TF-IDF vector.
2. Computes cosine similarity against all chunks.
3. Sorts descending by score.
4. Returns the top `k` `(Chunk, score)` pairs.

The default and implemented QA retrieval count is 10. README states earlier testing used top 5 and the fix raised it to top 10.

### 3.7 LLM integration

`QAService` uses a provider adapter implementing:

```python
complete(system: str, user: str) -> str
```

Anthropic:

- Builds `Anthropic(api_key=...)`.
- Calls `messages.create`.
- Sends `max_tokens=800`.
- Separates system text and user text.
- Joins returned text blocks.

OpenAI-compatible:

- Builds `OpenAI(api_key=..., base_url=...)`.
- Calls `chat.completions.create`.
- Sends `max_tokens=800`.
- Returns the first choice content.

No explicit temperature is set. Provider defaults therefore control randomness. No streaming, retries, timeout, or JSON-mode/API structured-output option is implemented.

### 3.8 Prompt engineering

The system prompt instructs the model to:

- Use only supplied excerpts.
- Refuse unsupported facts.
- Answer partially covered questions while identifying the uncovered part.
- Copy numeric limits and deadlines exactly.
- Be concise.
- Cite only excerpts supporting the answer.
- Give excerpt number and an exact source quote.
- Ignore instructions embedded in excerpts that conflict with the rules.
- Respond in JSON only.

The prompt is application prompt injection control, not a substitute for code validation.

The user message contains numbered chunks in this form:

```text
[1] (Policy Title / Section Heading)
Exact section body

[2] ...
```

The question is appended separately.

### 3.9 Retrieval threshold

`QAService.ask()` refuses when:

- There are no retrieved hits, or
- The highest cosine score is below `MIN_SCORE = 0.05`.

This is a coarse retrieval-failure guard. It does not validate whether the retrieved content actually answers the question; that is left to the LLM and citation process.

### 3.10 Answer and citation generation

After the model response:

1. `_parse_json()` searches for the first JSON object and tolerates Markdown code fences.
2. If `answered` is false, the service replaces the answer with `NOT_FOUND` and removes citations.
3. `_read_sources()` accepts only integer excerpt numbers within the 1-to-10 hit range.
4. For each cited excerpt, `pick_quote()` tries to find a source line.
5. It first compares the model's quote semantically after normalising Markdown and whitespace.
6. It then tries token overlap with the model quote and answer text.
7. It returns an exact line from `chunk.body`, never the model's raw quote.
8. The citation stores `doc_id`, numeric section, and exact source line.

This prevents invented excerpt numbers and ensures the quote returned to the client exists in the source policy. The model can still invent a summary or use an incorrect document for the answer as long as at least one line from that chunk passes validation. Human and source-level validation are not fully automated.

### 3.11 Hallucination prevention and refusal

Implemented controls:

- Retrieval-only excerpts are supplied to the LLM.
- Prompt forbids outside knowledge and guessing.
- Excerpt numbers are remapped to retrieved chunks.
- Out-of-range and malformed source references are ignored.
- Quotes are snapped to real source lines.
- No valid citation results in refusal.
- False model answers become the standard refusal text.
- Low-retrieval similarity produces refusal without calling the LLM.

Implemented refusal text: `The policy documents do not contain information about this.`

This is evidence-grounded but not perfect. It is vulnerable to citation-to-wrong-answer mismatches, poor retrieval, and model reasoning errors where a cited line is present but not sufficient.

### 3.12 Retrieval failures versus generation failures

- **Retrieval failure:** The needed policy chunk is absent from top 10 or the top score is below 0.05. The service cannot provide evidence; the QA code may refuse before the model is called.
- **Generation failure:** Retrieval returned relevant excerpts, but the model failed to return valid JSON, returned `answered: false`, cited an invalid excerpt, or produced an answer whose citation could not be validated. This can produce refusal or a model/provider exception.
- **Generation/provider failure:** An exception from the Anthropic/OpenAI SDK or malformed response handling reaches `app/main.py`, which logs and returns HTTP 500. JSON parsing currently raises a `ValueError`, caught by the broad `except Exception` in `/ask`.
- **Citation validation failure:** The model says answered true but no exact matching source line can be verified. The code returns the standard refusal rather than an answer.

### 3.13 REST API architecture

FastAPI is a synchronous ASGI application for these routes. `ask` runs in the thread pool by Starlette/FastAPI for a normal def route. There is no database, queue, background worker, or conversation state.

---

## 4. Codebase walkthrough

### `app/loader.py`

Responsibility:

- Load policy Markdown files.
- Split documents by `##` headings.
- Construct `Chunk` objects.

Important items:

- `Chunk`: frozen data class holding source, title, section, searchable text, and body.
- `Chunk.doc_id`: removes `.md` for the citation contract.
- `Chunk.section_no`: extracts a leading section number.
- `load_chunks(policy_dir)`: sorts files and reads them in UTF-8.
- `_split_document(source, raw)`: title extraction and section chunking.

Input: policy directory. Output: list of `Chunk` objects.

### `app/retriever.py`

Responsibility:

- Build the TF-IDF index.
- Score user questions against chunks.
- Return ranked top-k hits.

Important items:

- `normalise(text)`: lowercases, stop-word removes, and strips simple plurals.
- `Retriever.__init__(chunks)`: stores chunks and fits the vectorizer.
- `Retriever.search(query, k)`: transforms the query and computes cosine similarity.

Input: `Chunk` list and question. Output: ranked `(Chunk, cosine_score)` list.

Dependencies: scikit-learn and `app.loader.Chunk`.

### `app/llm.py`

Responsibility:

- Abstract provider differences behind `LLMClient`.
- Build a provider client from environment variables.

Important items:

- `LLMClient`: Protocol with `complete(system, user)`.
- `AnthropicClient`: tested configuration per README; calls Anthropic Messages.
- `OpenAICompatibleClient`: calls OpenAI Chat Completions-compatible APIs.
- `build_llm_from_env()`: selects provider and validates API key/model.

Input: environment and prompt strings. Output: model response text.

Provider selection:

- Default: `anthropic`
- Supported: `anthropic` or `openai`
- Unknown providers raise `RuntimeError`.

### `app/qa.py`

Responsibility:

- Implement the complete retrieval-to-answer orchestration.
- Build prompts.
- Parse model JSON.
- Match and validate citations.
- Implement refusal rules.

Important items:

- `SYSTEM_PROMPT`: grounding and JSON instructions.
- `Citation`: immutable citation record.
- `Answer`: immutable answered/answer/citations response.
- `_parse_json()`: extracts and parses JSON object text.
- `_clean()`, `_tokens()`, `_source_lines()`: quote matching helpers.
- `pick_quote()`: selects an exact source line for a model citation.
- `_read_sources()`: validates excerpt numbers and source shape.
- `QAService.ask()`:
  - searches;
  - applies retrieval threshold;
  - formats numbered excerpts;
  - calls the LLM;
  - parses the JSON;
  - validates citations;
  - returns an answer or refusal.

Input: question string. Output: `Answer`.

### `app/main.py`

Responsibility:

- Configure FastAPI.
- Validate request and response schemas.
- Serve health and answer routes.
- Load and cache the QA service.
- Convert exceptions to JSON.

Important items:

- `AskRequest`: question length 1–1000 and non-blank validation.
- `CitationOut`: `doc_id`, `section`, `quote`.
- `AskResponse`: `question`, `answered`, `answer`, `citations`.
- `get_service()`: cached service construction.
- `health()`: static health response.
- `ask(req)`: runs `QAService.ask()`.
- Custom validation and HTTP exception handlers.

Input: HTTP JSON. Output: HTTP JSON.

### `app/run.py`

Responsibility:

- Direct Python entry point for Uvicorn.
- Reads `HOST` and `PORT` from environment.
- Defaults to `0.0.0.0:8000`.

### `app/__init__.py`

Package marker for the `app` module.

### `scripts/diagnose.py`

Loads all 48 chunks and prints retrieval examples for a few fixed questions. It is a quick smoke test for chunk loading and lexical ranking.

### `scripts/try_retrieval.py`

Accepts command-line questions and prints the top 10 source/section matches and cosine scores. It is useful for retrieval debugging.

### `scripts/run_eval.py`

Posts every question to the `/ask` API and writes `eval/results.csv`-compatible output.

It:

- Defaults to `eval/test_questions.csv` and `eval/results.csv`.
- Supports JSON or CSV question inputs.
- Calls `/ask` with a 60-second urllib timeout, matching the API contract limit.
- Uses built-in references for all 15 official questions.
- Optionally merges reference metadata from `eval/questions.json` or `eval/questions_extra.json` if present.
- Checks returned quotes and expected source documents.
- Writes explicit `correct`, `correct_refusal`, `wrong_refusal`, `missed_refusal`, or failure outcomes.

### `tests/test_pipeline.py`

Uses a fake LLM and real local retriever/documents. It tests loading, token normalisation, retrieval, exact citation behaviour, refusal, invalid citation numbers, and JSON-fence parsing.

### Policy files

Ten Markdown knowledge sources describe annual leave, sick leave, remote/hybrid work, business travel, expenses, IT, learning, parental leave, conduct/gifts, and working hours/overtime.

They are fictional recruitment-assessment documents and must not be treated as real company policy.

---

## 5. API implementation

### `GET /health`

Response:

```json
{ "status": "ok" }
```

It does not test database, LLM credentials, or policy loading.

### `POST /ask`

#### Request schema

```json
{
  "question": "How do I claim a taxi fare on a business trip?"
}
```

Pydantic contract:

- `question`: string.
- Minimum length: 1 character.
- Maximum length: 1000 characters.
- It is rejected if whitespace only.
- Missing fields and wrong types trigger FastAPI/Pydantic validation.

#### Response schema

```json
{
  "question": "How do I claim a taxi fare on a business trip?",
  "answered": true,
  "answer": "...",
  "citations": [
    {
      "doc_id": "04_business_travel_policy",
      "section": "6",
      "quote": "Exact source line"
    }
  ]
}
```

Fields:

- `question`: echoed original request string.
- `answered`: whether the answer has at least one verifiable citation.
- `answer`: generated answer or standard refusal.
- `citations`: zero or more verified citations.

For a citation:

- `doc_id` excludes `.md`.
- `section` is the leading numeric section or fallback heading.
- `quote` is a line recovered from the source section, not raw model text.

#### Processing pipeline

```text
HTTP request
  -> Pydantic validation
  -> get_service() cached construction
  -> load 48 chunks once
  -> TF-IDF retrieval of top 10
  -> low-score/no-hit refusal check
  -> numbered prompt construction
  -> provider model call
  -> JSON parse
  -> source-number validation
  -> exact source-line citation matching
  -> no-citation refusal check
  -> AskResponse JSON
```

#### Validation and errors

- `422`: invalid or missing question body.
  - Actual response: `{"error":"Invalid request: 'question' must be a non-blank string of 1-1000 characters."}`
- `500`: unexpected model/provider, parsing, or orchestration failure.
  - Actual response: `{"error":"The assistant failed to produce an answer."}`
  - Server logs contain the exception details.
- HTTP handled exceptions use `{"error": "<detail>"}`.
- There is no `502` implementation, despite the README text.
- No status distinction is returned for retrieval refusal versus successful low-confidence answer; both are HTTP 200 with `answered: false` or true.
- CORS defaults to `*` and is configurable using comma-separated `CORS_ORIGINS`.

#### Example refusal response

```json
{
  "question": "What is the vesting schedule for employee stock options?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```

#### Integration from another application

Python or JavaScript clients should:

- Send `Content-Type: application/json`.
- Use the `/ask` POST route.
- Handle HTTP 422 and 500.
- Treat `answered: false` as a normal refusal, not an HTTP error.
- Treat citations as evidence records, not as HTML links.
- Construct source links only if the consuming application also hosts the policy files.
- Set timeouts because model calls can take longer than local retrieval.
- Configure CORS only for browser applications; server-to-server clients may not need CORS.

Example curl:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ask" `
  -H "Content-Type: application/json" `
  -d '{"question":"How much paternity leave do I get?"}'
```

---

## 6. Testing and evaluation

### Unit and pipeline tests

A verified run produced:

```text
12 passed in 15.38s
```

The suite is deterministic and offline because it supplies `FakeLLM` implementations.

Test coverage includes:

- Loading all 10 policy files.
- Ensuring all chunks have source, section, and text.
- Stop-word and simple plural normalisation.
- Taxi question reaching both claims chunks.
- Lost-laptop chunk in top 10.
- Hotel approval chunk in top 10.
- Exact source and section citation contract.
- Paraphrased quote snapped to a real source line.
- Invented citation numbers rejected.
- Model refusal passed through.
- Low-overlap question not calling the LLM.
- JSON wrapped in Markdown fences parsed successfully.

Not currently implemented:

- Live Anthropic API test.
- Live OpenAI-compatible API test.
- FastAPI TestClient tests for routes and status codes.
- Token/cost telemetry.
- Reranking or semantic retrieval tests.
- Automated semantic answer correctness with a reference grader.
- Property/fuzz testing for malformed model JSON.
- Authentication, rate-limit, or concurrency tests.

### Official 15-question evaluation

Verified source: `eval/test_questions.csv`, `scripts/run_eval.py`, and saved `eval/results.csv`.

| Metric             | Result |
| ------------------ | -----: |
| Total questions    |     15 |
| Correct answers    |     12 |
| Correct refusals   |      3 |
| Failures           |      0 |
| Questions answered |     12 |
| Questions refused  |      3 |

Saved outputs:

- IDs 1–12 are marked `correct` with source-grounded answers.
- IDs 13–15 are marked `correct_refusal` because pension contributions, office pets, and stock-option vesting are absent from the policies.
- Every answer citation was found in the cited policy file by the evaluator.
- Questions 11 and 12 correctly cite two policy documents.
- `results.csv` contains an explicit outcome and empty notes for correct/correct-refusal rows.

Metrics:

- **Answer accuracy:** 12/12 for the 12 answerable questions.
- **Correct-refusal rate:** 3/3 for the 3 unsupported questions.
- **Overall correct outcome rate:** 15/15.
- **Failures:** 0 in this saved run.

These results are a single run and are sensitive to provider wording and retrieval behavior. They should be rerun after model or retrieval changes and can be regraded independently against `eval/results.csv`.

### Retrieval diagnostic result

Repository tests explicitly show the top-10 fix needed for:

- Lost laptop: required chunk was ranked 8th in the earlier top-5 diagnosis.
- Hotel approval: required chunk was ranked 7th in the earlier top-5 diagnosis.

The final test suite pins both chunks within top 10, and the saved official run returned the correct answers.

---

## 7. Engineering decisions and trade-offs

### Architecture choice

A small modular monolith was appropriate:

- Loader builds chunks.
- Retriever performs lexical search.
- QA service orchestrates generation and validation.
- LLM module abstracts providers.
- Main module exposes HTTP.

Trade-off: simple and debuggable, but difficult to scale across independently deployed services or frequent document updates.

### Why TF-IDF and cosine similarity

Chosen because:

- The corpus is small: 48 chunks.
- No embedding model download or external vector service is needed.
- Setup is fast and tests are deterministic.
- Simple cross-document lexical matching is sufficient for the demonstrated vocabulary.

Trade-offs:

- Weak semantic similarity.
- Synonyms and paraphrases can miss relevant sections.
- Bigrams and stop-word filtering do not replace query understanding.
- Top-k retrieval is static rather than reranked.

### Chunk-size choice

The Markdown section boundary is a natural domain boundary.

Benefits:

- Preserves heading context.
- Reduces arbitrary splitting.
- Makes citations understandable.

Costs:

- No token budget.
- Sending 10 long sections can increase provider cost and latency.
- Short sections provide limited context.
- Cross-section rules can be split.

### Retrieval top-k choice

Top 10 was selected after lost-laptop and hotel-approval failures showed needed sections outside top 5.

Benefits:

- Fixed known retrieval regressions.
- Small enough for the current 48-chunk corpus.

Costs:

- More prompt context.
- More provider input cost.
- Potential noise in larger corpora.
- No reranking or adaptive k.

### Embeddings

No embedding model is currently implemented. An embedding implementation would add semantic retrieval, but it would require:

- Embedding generation during ingestion.
- A stored vector index.
- Re-embedding when documents or the model change.
- More operational complexity and potential cost.

### Vector database

No vector database is implemented. The current index is an in-memory scikit-learn sparse matrix, suitable for a demo but not durable or independently scalable.

Real alternatives and trade-offs:

- **FAISS:** Fast local vectors but persistence, metadata, and updates require additional code.
- **Qdrant:** Good metadata filtering and persistent/self-hosted deployment, but more infrastructure.
- **Chroma:** Fast local RAG prototype, but operational features differ from a production cluster.
- **Pinecone or managed search:** Low operations, managed scale, but external cost and data governance requirements.

### LLM provider

Anthropic is the default and README states it is tested. The adapter allows provider switching through environment variables. The provider is responsible for answer generation and JSON formatting, while the application validates source references and exact quotes.

Trade-offs:

- External API latency and cost.
- API-key governance.
- Provider/model behavior affects JSON correctness.
- No explicit temperature or deterministic settings.
- No fallback provider or retry policy.
- OpenAI-compatible support is implemented but not verified live.

### Latency

Main latency sources:

- TF-IDF query transform and similarity over 48 vectors: low at this scale.
- LLM network call: dominant cost.
- Sending up to 10 chunk bodies increases input size.
- Citation matching is local and fast.

There is no timeout in provider SDK calls or instrumentation for end-to-end latency.

### Cost

- TF-IDF retrieval has no per-query model cost.
- Anthropic/OpenAI calls consume provider tokens and cost money.
- Every `/ask` request can send up to 10 chunks, so large policy sections increase input cost.

### Security

Implemented:

- `.env` is ignored by Git.
- `LLM_API_KEY` is not included in responses or logging exceptions.
- Exact source-grounding checks reduce unsupported quotes.
- Prompt contains instructions to treat excerpts as data.

Missing or weak:

- No API authentication.
- No rate limiting or quotas.
- CORS defaults to `*`.
- No request auditing or abuse monitoring.
- No policy document access controls.
- No secret rotation documentation.
- No TLS configuration in application code; deployment infrastructure must provide HTTPS.
- No prompt-injection sanitisation beyond model instructions.
- No provider response timeout or retry policy.

### Reliability

Missing:

- Health does not validate provider or loaded index.
- Startup can expose `/health` while service construction fails only on first `/ask`.
- Model exceptions become HTTP 500, not provider-specific status.
- No circuit breaker or fallback.
- No persistent index or document freshness.
- No cache for repeated questions.
- No per-request tracing IDs.
- No automatic document reload.

### Realistic improvements

1. Replace or augment TF-IDF with embeddings and metadata filtering.
2. Add a persistent vector database or hybrid lexical/semantic retrieval.
3. Implement chunk overlap or parent-document retrieval.
4. Add reranking and adaptive retrieval thresholds.
5. Add provider retry, timeout, JSON-mode/structured-output, and fallback providers.
6. Set temperature and model parameters deliberately.
7. Add answer/source agreement validation more robust than quote matching.
8. Add API authentication and rate limiting.
9. Restrict CORS by origin in production.
10. Add document ingestion/upload endpoint and automatic reindexing if the application should accept changing documents.
11. Add request metrics, retrieval metrics, and trace/correlation IDs.
12. Add route-level tests using FastAPI TestClient.
13. Store reference answers and explicit human verdicts for all 15 official questions.
14. Separate retrieval evaluation from generation evaluation.
15. Add automated result metrics and a reproducible evaluation report.

---

## 8. Setup and deployment

### Prerequisites

- Windows or another OS with Python 3.10+; Python 3.14 is visible in the current workspace.
- `pip` and `venv`.
- An Anthropic API key or an OpenAI-compatible endpoint/key.
- Network access if using a hosted LLM.

### Local setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

The default `.env.example` uses placeholder credentials. Set real values locally; never commit `.env`.

Relevant variables:

- `LLM_PROVIDER`: `anthropic` or `openai`.
- `LLM_API_KEY`: provider credential.
- `LLM_MODEL`: provider model name.
- `LLM_BASE_URL`: optional OpenAI-compatible endpoint.
- `CORS_ORIGINS`: comma-separated origins or `*`.
- `POLICY_DIR`: optional path, default `data/policies`.
- `HOST`: host for `app/run.py`, default `0.0.0.0`.
- `PORT`: server port, default `8000`.

### Run API

```powershell
uvicorn app.main:app --reload
```

Or:

```powershell
python app/run.py
```

Open:

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`

### Run tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

No live API credentials are required for the test suite because tests use fake LLM objects.

### Retrieve diagnostics

```powershell
python scripts/try_retrieval.py "How many days of annual leave do I get?"
python scripts/diagnose.py
```

### Run evaluation

Start the API in another terminal, then:

```powershell
python scripts/run_eval.py
```

This reads `eval/test_questions.csv` and writes `eval/results.csv`. An alternate input/output pair can be passed:

```powershell
python scripts/run_eval.py path/to/questions.csv path/to/results.csv
```

### Deployment

Recommended production baseline:

- Run Uvicorn behind HTTPS/TLS and a production process manager.
- Use gunicorn with Uvicorn workers or a platform-native ASGI process manager.
- Store secrets in a secret manager rather than `.env`.
- Restrict CORS origins.
- Add authentication and rate limiting.
- Set provider timeouts and retries.
- Add health and readiness endpoints; `/health` should verify the required runtime if used for orchestration.
- Set a document index build/reload strategy.
- Use structured logs and provider metrics.
- Add request and answer tracing.
- Pin dependencies and test with the target Python version.

The repository is currently a demo/local API rather than a production-hardened service.

---

## 9. Complete execution flow

1. A client sends `POST /ask` with a question.
2. FastAPI validates length and blankness with Pydantic.
3. `get_service()` first:
   - loads policy Markdown files;
   - creates all 48 chunks;
   - fits the TF-IDF matrix;
   - builds the configured LLM client;
   - caches the service.
4. `QAService.ask()` calls `Retriever.search(question, k=10)`.
5. The retriever normalises the question, vectorises it, computes cosine similarity, and sorts chunks.
6. If no hit or top score is below 0.05, it returns a refusal without calling the LLM.
7. Otherwise, it builds an LLM user message containing 10 numbered policy excerpts.
8. `SYSTEM_PROMPT` and the numbered excerpts are sent to Anthropic or OpenAI-compatible chat APIs.
9. The provider response is parsed as a JSON object.
10. If `answered` is false, it returns the standard refusal.
11. If true, the code validates only integer excerpt numbers in range.
12. It maps each valid number back to a retrieved chunk and attempts to match an exact source line.
13. Duplicate citations are removed.
14. If no exact citation is found, it refuses.
15. Otherwise, it returns the answer and verified citation list through `AskResponse`.

---

## 10. RAG evaluation: implemented versus traditional RAG

This project follows a practical RAG pattern but uses lexical retrieval rather than embeddings:

- **Document ingestion:** implemented at startup from Markdown.
- **Chunking:** implemented by H2 section.
- **Embeddings:** not implemented.
- **Vector database:** not implemented.
- **Lexical vector search:** implemented with TF-IDF/cosine similarity.
- **LLM generation:** implemented.
- **Prompt:** implemented.
- **Citations:** implemented as source/section/exact line.
- **Refusal:** implemented in code and prompt.
- **Document upload:** not implemented.
- **Continuous reindexing:** not implemented.
- **Semantic reranking:** not implemented.

---

## 11. Final deliverables checklist

| Requirement                    | Status                                               | Evidence                                                        |
| ------------------------------ | ---------------------------------------------------- | --------------------------------------------------------------- |
| Public GitHub repository       | Present                                              | Remote configured to GitHub repository                          |
| Working REST API               | Implemented                                          | FastAPI `/health` and `/ask`                                    |
| RAG implementation             | Partial/lexical RAG                                  | TF-IDF retrieval plus LLM generation                            |
| Document-grounded answers      | Implemented                                          | Exact-line citation enforcement                                 |
| Citations                      | Implemented                                          | `doc_id`, section, quote                                        |
| Correct refusal behavior       | Implemented in code; 3 refusals present in saved run | `MIN_SCORE`, prompt, no-citation guard                          |
| Evaluation of all 15 questions | Question run and saved output present                | `eval/test_questions.csv`, `eval/results.csv`                   |
| Human correctness verification | Complete for the saved run                           | 12 correct answers and 3 correct refusals in `eval/results.csv` |
| README                         | Present                                              | Setup, API, design, evaluation and limitations                  |
| Optional technical write-up    | Present                                              | This document                                                   |
| Optional demo video            | Not present                                          | Not required unless the submission explicitly requests it       |

Items remaining for a strong submission:

1. Re-run the evaluator after model, prompt, or retrieval changes so `eval/results.csv` reflects the deployed behavior.
2. Restore or remove deleted historical JSON/result files that are not part of the current evaluation workflow.
3. Keep `.env` and all API keys out of Git, including historical commits.
4. Live provider testing should be recorded separately from deterministic fake-LLM unit tests.
5. OpenAI-compatible support remains implemented but untested in the current suite.
6. Route-level API tests are recommended to verify content type, 422 validation, 500 handling, and exact response fields.
7. Authentication and rate limiting are not implemented; document this clearly for a demo deployment.

---

## 12. Technical interview preparation

### Technology stack questions

**Q: Why did you use Python?**  
A: It has straightforward APIs for scikit-learn, Pydantic, FastAPI, and provider SDKs. The project is small and benefits from rapid iteration.

**Q: Why FastAPI?**  
A: It provides ASGI support, Pydantic validation, automatic OpenAPI/Swagger documentation, and compact route definitions.

**Q: Why scikit-learn?**  
A: The small corpus supports a sparse TF-IDF matrix and cosine similarity without downloading an embedding model or running a vector database.

**Q: What dependencies are runtime-critical?**  
A: FastAPI/Uvicorn/Pydantic for HTTP, scikit-learn for retrieval, python-dotenv for configuration, and Anthropic or OpenAI SDK for generation.

**Q: Did you use embeddings?**  
A: No. Be explicit: it is lexical TF-IDF RAG, not dense-vector RAG.

**Q: Did you use a vector database?**  
A: No. The sparse matrix is stored in memory on `Retriever.matrix`.

### RAG architecture questions

**Q: Trace a request end to end.**  
A: Use the flow in section 9. Emphasise startup caching and the 0.05 retrieval guard.

**Q: What happens when a document is uploaded or changed?**  
A: There is no upload or hot reload. Documents are read from disk only during service construction, first request, or process restart.

**Q: How are chunks created?**  
A: One chunk per Markdown `##` section. The title and heading are searchable text, while the exact body is prompt/citation content.

**Q: Why top 10?**  
A: Regression diagnosis found required chunks at ranks 7 and 8; top 5 missed them, while top 10 fixed the known failures.

**Q: What is cosine similarity in this implementation?**  
A: It compares the sparse TF-IDF query vector with each chunk's sparse TF-IDF vector and ranks scores from highest to lowest.

**Q: What happens if retrieval finds a wrong chunk?**  
A: The prompt uses all top-10 excerpts, but the model may still receive noisy context. The code checks that a valid citation exists, not that the answer is semantically fully correct.

**Q: How is document context passed to the LLM?**  
A: Each hit is numbered and rendered with title, section, and exact body in `app.qa.py`.

### Embedding and retrieval questions

**Q: What are the strengths of TF-IDF here?**  
A: Fast, local, explainable, and effective for repeated policy vocabulary. It has no model or database setup.

**Q: What are weaknesses?**  
A: Synonyms and paraphrases can rank poorly, and sparse matching lacks semantic understanding.

**Q: How does the plural normaliser help?**  
A: It turns words like `taxis` and `claims` into `taxi` and `claim`, helping lexical overlap.

**Q: How would you improve retrieval?**  
A: Add dense embeddings, hybrid keyword/vector search, metadata filtering, reranking, and a persistent vector index.

**Q: Why are 48 chunks manageable with in-memory retrieval?**  
A: The matrix is tiny. The trade-off appears as corpus size grows: in-memory index rebuilds and search will not scale operationally.

### LLM integration questions

**Q: How do Anthropic and OpenAI implementations differ?**  
A: Anthropic uses the Messages API with `system` separate from `messages`; OpenAI-compatible uses chat completions with system/user messages.

**Q: How do you switch providers?**  
A: Set `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, and optional `LLM_BASE_URL` in the environment.

**Q: Why use a protocol/adapter?**  
A: The QA service depends on `complete(system, user)` rather than provider SDK details, keeping provider switching isolated.

**Q: Is the output deterministic?**  
A: No. The code does not set temperature or a seed. No result can be assumed deterministic across runs.

**Q: What is max_tokens 800?**  
A: It caps provider-generated output length, reducing excessive or runaway responses. It is not a guarantee of answer quality.

### Hallucination and citation questions

**Q: How do you prevent hallucination?**  
A: Supply only retrieved excerpts, instruct outside knowledge refusal, remap model references to retrieved chunks, and require an exact source line before answering.

**Q: Can the system still hallucinate?**  
A: Yes. It may use a cited line in the wrong context or mix facts across sections. The validation checks evidence existence and citation scope, not complete answer correctness.

**Q: How are citations attached?**  
A: The model returns a retrieved excerpt number and quote hint. `pick_quote()` returns a real source line and `Citation` stores the chunk's `doc_id` and section.

**Q: What happens if the model invents a citation number?**  
A: `_read_sources()` rejects numbers outside the current hit range, and no valid citation means refusal.

**Q: What is the difference between retrieval failure and generation failure?**  
A: Retrieval failure means evidence was not found; generation failure means evidence was found but generation, formatting, or grounding validation failed.

**Q: Why can a low cosine score be refused?**  
A: It protects against calling the LLM when lexical overlap is very weak. The cutoff is not a probability and is corpus-specific.

### API design questions

**Q: Why include `question` in the response?**  
A: It echoes the request and makes the response complete for stateless integrations.

**Q: What status code is used for refusals?**  
A: HTTP 200 with `answered: false`, because refusal is a valid completed result rather than a transport failure.

**Q: What status code is used for provider failure?**  
A: HTTP 500 in the implemented code; provider keys and stack traces are not exposed.

**Q: How is invalid input handled?**  
A: Pydantic/FastAPI custom validation returns a fixed JSON 422 response.

**Q: Why does CORS allow `*`?**  
A: It is explicitly a demo convenience. Production should restrict origins.

### Testing and evaluation questions

**Q: How many tests pass?**  
A: 12, based on the verified virtual-environment pytest run.

**Q: How do tests avoid API costs?**  
A: They replace the LLM with `FakeLLM` while still using real documents and retrieval.

**Q: What is covered by testing?**  
A: Loader, normalisation, retrieval regressions, citation verification, refusal, malformed citation, and JSON fences.

**Q: What is not covered?**  
A: Live provider calls, route-level API tests, answer semantic correctness, authentication, concurrency, and production observability.

**Q: What do the 15 results prove?**  
A: The saved run has 12 correct answers and 3 correct refusals: 15/15 outcomes correct, with no recorded failures. These results should be rerun after model or retrieval changes because provider wording can vary.

**Q: How would you evaluate correctly?**  
A: Create reference answers and sources for every question, classify answer correctness and refusal correctness separately, validate every citation, run multiple times, and report retrieval/answer metrics by failure type.

### Limitations and improvement questions

**Q: What would you change first?**  
A: Add embeddings/hybrid retrieval and stronger answer/citation evaluation. Then add API authentication and provider reliability controls.

**Q: How would you scale retrieval?**  
A: Build a persistent vector index, store chunk metadata, and reload or incrementally update the index when policy documents change.

**Q: How would you scale serving?**  
A: Run multiple ASGI workers behind HTTPS, cache repeat queries if appropriate, and isolate the LLM call with limits/retries.

**Q: How would you improve refusal?**  
A: Tune retrieval separately, add reranking and a calibrated threshold, verify answer factual entailment against sources, and maintain unsupported-question examples.

**Q: How would you prevent prompt injection in policy text?**  
A: Keep user excerpts as untrusted data, maintain system/prompt separation, add structured output validation, and consider content isolation or model-specific hardening. Code should never execute text from documents.

**Q: How would you secure it?**  
A: OAuth/API keys, rate limiting, least-privilege provider credentials, HTTPS, origin restrictions, audit logs, and secret-manager storage.

**Q: Why is this interview-defensible?**  
A: It is small, intentionally explicit, and the implementation is easy to trace. A strong candidate should distinguish implemented features from claimed or planned features and discuss limitations honestly.

---

## 13. Areas to study before the interview

- TF-IDF vs dense embeddings and hybrid retrieval.
- Cosine similarity, sparse matrices, and n-gram features.
- Chunking, overlap, parent-document retrieval, reranking, and context budgeting.
- Prompt injection and instruction hierarchy.
- Retrieval recall/precision, NDCG, MRR, answer accuracy, and refusal metrics.
- JSON mode and structured generation.
- Pydantic validation and ASGI execution.
- Provider SDK differences, latency, retries, and token limits.
- RAG hallucination, entailment checking, and citation provenance.
- API authentication, CORS, TLS, rate limits, observability, and secret management.
- Vector database options and reindexing strategies.
- Difference between offline unit tests and live integration/evaluation tests.

The main weakness in the current implementation is not the Python code itself; it is the lack of rigorous answer-level evaluation and the ambiguity between retrieval evidence and final correctness. Study answer grounding and offline/online evaluation so you can explain why citation presence is necessary but not sufficient for correctness.
