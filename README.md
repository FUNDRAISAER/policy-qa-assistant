# Policy Q&A Assistant

A RAG service that answers employee questions **only** from company policy documents, cites the source for every answer, and refuses when the documents don't contain the answer.

## How it works

1. **Load:** each policy file is split into one chunk per `##` section, keeping the file name and section heading for citations (`app/loader.py`).
2. **Retrieve:** TF-IDF over the chunks, with a small normaliser that strips plurals ("taxis" matches "taxi"). The top 10 chunks go to the model (`app/retriever.py`).
3. **Generate:** the LLM gets the numbered excerpts and must answer in JSON using only those excerpts (`app/qa.py`).
4. **Cite:** the model returns excerpt *numbers*; our code maps them to real file and section names. A model cannot cite a document that was not retrieved.
5. **Refuse:** if the model says the excerpts don't cover the question, or returns no valid citation, the response is `answered: false` with no citations.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Edit `.env` and set your key:

```
LLM_PROVIDER=anthropic
LLM_API_KEY=<your key>
LLM_MODEL=claude-haiku-5-5
```

Run:

```bash
uvicorn app.main:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

## Using a different model provider

The LLM layer is an adapter (`app/llm.py`). Switch providers with environment variables only.

| Provider | Settings |
|---|---|
| Anthropic (default, tested) | `LLM_PROVIDER=anthropic`, `LLM_API_KEY`, `LLM_MODEL` |
| OpenAI or any OpenAI-compatible API (implemented, **not yet tested**) | `LLM_PROVIDER=openai`, `LLM_API_KEY`, `LLM_MODEL`, and `LLM_BASE_URL` for non-OpenAI services (for example `http://localhost:11434/v1` for Ollama) |

## API

### `POST /ask`

Request:
```json
{ "question": "How do I claim a taxi fare on a business trip?" }
```

Response:
```json
{
  "answered": true,
  "answer": "Taxi fares not booked by the Travel Desk are claimed under the Expense Reimbursement Policy (FIN-01). Submit the claim in Spendly within 30 days, with a receipt.",
  "citations": [
    { "source": "04_business_travel_policy.md", "section": "6. Claims" },
    { "source": "05_expense_reimbursement_policy.md", "section": "2. Submitting claims" }
  ]
}
```

When the documents don't contain the answer: `"answered": false`, an explanation in `answer`, and `"citations": []`.

Errors: `422` for an invalid body (question must be 3 to 1000 characters), `502` if the model call fails. `GET /health` returns `{"status": "ok"}`. CORS is enabled so a separate front end can call the endpoint (configure with `CORS_ORIGINS`).

## Evaluation

`scripts/run_eval.py` sends every question in `eval/questions.json` to the running server, then reports each verdict and a summary. Answers must still be read by a human against the `expected` field, because a correct citation does not prove a correct answer.

```bash
python scripts/run_eval.py                              # the 15 official questions
python scripts/run_eval.py eval/questions_extra.json    # 12 additional questions
```

| Run | Answered correctly | Correctly refused | Failed |
|---|---|---|---|
| Baseline (top 5 chunks) | 10 / 12 | 3 / 3 | 2 (#7, #11) |
| After fix (top 10 chunks) | 12 / 12 | 3 / 3 | 0 |

The 12 additional questions (written by me with the policies open, not used for tuning) scored 12 / 12 including 3 / 3 refusals.

### What failed and why

Questions #7 (lost laptop) and #11 (hotel approval) failed at baseline. The model behaved correctly: it said the excerpts didn't cover the question, because retrieval had not surfaced the right chunks. Diagnosis showed the needed chunks ranked 8th and 7th, just outside the top 5. Raising `k` from 5 to 10 fixed both without breaking any refusal. `tests/test_pipeline.py` has regression tests that pin this behaviour.

## Tests

```bash
python -m pytest -q
```

The tests use a fake LLM, so they run offline and are deterministic.

## Design decisions and trade-offs

- **Section-level chunks** keep each rule with its conditions and give precise citations.
- **TF-IDF instead of embeddings:** zero setup, no model download, and enough for this corpus. The `Retriever` class is isolated so embeddings can replace it.
- **Citations by excerpt number** so the model cannot invent a source.
- **"No valid citation, no answer"** is enforced in code, not only in the prompt.
- **Provider adapter** so any model or API key can be used without code changes.

## Known limitations

- **Keyword retrieval cannot match synonyms** ("laptop" vs "device"). It works here because questions share vocabulary with the policies. Embeddings or a reranker are the next step.
- **Retrieving 10 chunks is cheap on 48 chunks** but will not scale to a large corpus.
- **Output is not fully deterministic.** I do not set a temperature, so wording can vary between runs. Results above are from single runs.
- **The 15 official questions informed the `k` change,** so the score on them is optimistic. The extra questions were not used for tuning, but I wrote them myself.
- **No authentication or rate limiting** on `/ask`, and CORS defaults to `*`. Fine for a demo, not for production.
- **The index is rebuilt in memory at startup,** and policy files are not reloaded while the server runs.
- **Only the Anthropic path has been tested.**

## Project structure

```
app/        loader, retriever, llm adapters, QA service, FastAPI app
data/       policy documents
eval/       evaluation questions
scripts/    evaluation runner, retrieval diagnostics
tests/      pipeline tests
```