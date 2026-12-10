# API Contract

## General

- Default server port: `8000`; configurable with `PORT` and Uvicorn options.
- Request and response `Content-Type`: `application/json`.
- An individual request must return within 60 seconds.

## `GET /health`

Response `200`:

```json
{ "status": "ok" }
```

## `POST /ask`

### Request

```json
{ "question": "How much paternity leave do I get?" }
```

`question`:

- required;
- JSON string;
- 1–1000 characters after API validation;
- not blank/whitespace only.

### Answered response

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

Citation fields:

- `doc_id`: policy filename without `.md`.
- `section`: top-level heading number, such as `"4"`.
- `quote`: text copied from the policy. Markdown symbols and extra whitespace are ignored by automated citation checks.

### Refused response

```json
{
  "question": "Can I bring my dog to the office?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```

A response with `answered: true` must contain at least one citation. A response with `answered: false` must contain an empty array.

## Errors

Invalid request: HTTP `422`:

```json
{
  "error": "Invalid request: 'question' must be a non-blank string of 1-1000 characters."
}
```

Internal/provider failure: HTTP `500`:

```json
{ "error": "The assistant failed to produce an answer." }
```

Internal failures must not return HTTP 200 with `answered: false`.
