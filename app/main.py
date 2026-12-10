import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.llm import build_llm_from_env
from app.loader import load_chunks
from app.qa import QAService
from app.retriever import Retriever

load_dotenv()
logger = logging.getLogger("policy_qa")

POLICY_DIR = Path(os.getenv("POLICY_DIR", "data/policies"))


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class CitationOut(BaseModel):
    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: list[CitationOut]


app = FastAPI(title="Policy Q&A Assistant")

# CORS_ORIGINS="*" is fine for a demo; restrict to known front-end origins in production.
origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]
app.add_middleware(
    CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"]
)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid request: 'question' must be a non-blank string of 1-1000 characters."},
    )


@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})


@lru_cache
def get_service() -> QAService:
    retriever = Retriever(load_chunks(POLICY_DIR))
    return QAService(retriever, build_llm_from_env())


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        result = get_service().ask(req.question)
    except Exception:
        # Log details server-side; never leak keys or stack traces to the client.
        logger.exception("Failed to answer question")
        return JSONResponse(
            status_code=500,
            content={"error": "The assistant failed to produce an answer."},
        )
    return AskResponse(
        question=req.question,
        answered=result.answered,
        answer=result.answer,
        citations=[
            CitationOut(doc_id=c.doc_id, section=c.section, quote=c.quote)
            for c in result.citations
        ],
    )