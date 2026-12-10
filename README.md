# Policy Q&A Assistant

A Python RAG-style assistant that answers employee policy questions only from 10 fictional Markdown policy documents. It cites the document and section supporting each answer and refuses when the documents do not contain the answer.

## Implemented design

1. **Document loading:** `app/loader.py` reads all `*.md` files under `data/policies` as UTF-8.
2. **Chunking:** one chunk is created for each Markdown `##` section. A chunk keeps the file name, document title, heading, section body, and searchable text.
3. **Retrieval:** `app/retriever.py` builds a TF-IDF index over 48 section chunks. It lowercases text, removes English stop words, and strips simple final-s plurals. It retrieves the top 10 chunks using cosine similarity.
4. **Generation:** `app/qa.py` sends the question and numbered retrieved excerpts to the configured LLM. The prompt requires JSON, evidence-only answers, and source excerpts.
5. **Citations:** the model returns excerpt numbers and quote hints. The application maps those numbers to real retrieved chunks and snaps quotes to exact source lines. If no valid citation can be verified, the answer is refused.
6. **Refusal:** the service refuses when retrieval has no hit or the top cosine score is below `0.05`, the model says the excerpts do not answer the question, or a citation cannot be verified.

This implementation uses **TF-IDF rather than embeddings**. It is a small lexical RAG implementation with an in-memory index, not a dense-vector or persistent vector-store implementation.

## Setup

Prerequisites:

- Python 3.10 or newer
- `pip` and `venv`
- An Anthropic API key or an OpenAI-compatible API endpoint and key

Windows setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS/Linux setup:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`. Never commit this file:

```dotenv
LLM_PROVIDER=anthropic
LLM_API_KEY=your-key-here
LLM_MODEL=claude-haiku-5-5
LLM_BASE_URL=
CORS_ORIGINS=*
POLICY_DIR=data/policies
PORT=8000
HOST=0.0.0.0
```

`LLM_PROVIDER=openai` enables the OpenAI-compatible adapter. Set `LLM_BASE_URL` for providers or local servers that expose an OpenAI-compatible chat endpoint.

## Start the service

```powershell
python app/run.py
```

Or use Uvicorn directly:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Health check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Response:

```json
{ "status": "ok" }
```

## POST /ask

Request:

```json
{ "question": "How much paternity leave do I get?" }
```

Answered response:

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "Fathers and partners receive 10 working days of paternity leave at full pay.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive 10 working days of paternity leave at full pay."
    }
  ]
}
```

Refused response:

```json
{
  "question": "Can I bring my dog to the office?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```

Rules:

- `question` is required and must be a non-blank string of 1–1000 characters.
- `Content-Type` must be `application/json`.
- `answered: true` requires at least one citation.
- `answered: false` requires an empty citation array.
- A provider or internal failure returns HTTP 500 rather than a 200 refusal:

```json
{ "error": "The assistant failed to produce an answer." }
```

Invalid requests return HTTP 422:

```json
{
  "error": "Invalid request: 'question' must be a non-blank string of 1-1000 characters."
}
```

Example call:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ask" `
  -H "Content-Type: application/json" `
  -d '{"question":"How much paternity leave do I get?"}'
```

## Tests

With the virtual environment active:

```powershell
python -m pytest -q
```

The tests use `FakeLLM` implementations and real policy files. They run offline and do not require provider credentials. Verified test count: 13 passing tests.

## Run the 15-question evaluation

Start the API first, then run:

```powershell
python scripts/run_eval.py
```

The script:

- reads `eval/test_questions.csv`;
- sends every question to `POST /ask`;
- validates whether returned quotes exist in the source document;
- checks expected source documents;
- writes `eval/results.csv`;

The API URL can be overridden:

```powershell
$env:API_URL="http://127.0.0.1:8000/ask"
python scripts/run_eval.py
```

## Evaluation summary

Final manual/source-grounded evaluation of the saved 15-question API run:

| Metric           | Count |
| ---------------- | ----: |
| Total questions  |    15 |
| Correct answers  |    12 |
| Correct refusals |     3 |
| Failures         |     0 |

The 12 answered questions are IDs 1–12. The 3 unsupported questions are IDs 13–15 and were refused correctly:

- pension contribution percentage;
- bringing a dog to the office;
- employee stock-option vesting schedule.

The evaluator's source/citation checks passed for the saved run. Answers and outcomes in `eval/results.csv` should still be rechecked after provider/model changes because model wording and retrieval can vary.

## Design decisions

- **Section-level chunks:** keep one policy rule or related set of rules together and enable precise document/section citations.
- **TF-IDF instead of embeddings:** simple, deterministic, local, and sufficient for the small 48-chunk corpus. It avoids model-download or vector-service setup.
- **Top 10 chunks:** baseline top-5 retrieval missed the lost-laptop and hotel-approval sections, ranked 8th and 7th respectively. Regression tests now require the needed sections to appear in top 10.
- **Cosine similarity:** scores lexical TF-IDF question/chunk overlap.
- **Citation by excerpt number:** the model cannot directly name a source; the application maps a number to a retrieved chunk.
- **No valid citation, no answer:** exact source-line validation is enforced in code rather than relying on the prompt alone.
- **Provider adapter:** Anthropic and OpenAI-compatible providers share a `complete(system, user)` protocol.

## Known limitations

- Retrieval is keyword-based and can miss synonyms or broad paraphrases.
- The index is rebuilt in memory at startup and is not reloaded if policy files change while the server runs.
- No upload or document reindex endpoint exists.
- Top-10 retrieval can add noise and is not reranked or metadata-filtered.
- The LLM temperature is not explicitly controlled, so wording may vary.
- The Anthropic path is the default and tested provider configuration; the OpenAI-compatible path is implemented but should be separately tested.
- No authentication or rate limiting is implemented.
- CORS defaults to `*` and must be restricted for production.
- Provider calls have no application-level retry or circuit-breaker policy.

## Project structure

```text
app/        Loader, retriever, LLM adapters, QA service, FastAPI app
 data/       Fictional policy documents
 eval/       15 official test questions and results.csv
 scripts/    Evaluation and retrieval diagnostics
 tests/      Offline pipeline tests
```
