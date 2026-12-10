import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.llm import build_llm_from_env
from app.loader import load_chunks
from app.qa import QAService
from app.retriever import Retriever

load_dotenv()
logger = logging.getLogger("policy_qa")

POLICY_DIR = Path(os.getenv("POLICY_DIR", "data/policies"))


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class CitationOut(BaseModel):
    source: str
    section: str


class AskResponse(BaseModel):
    answered: bool
    answer: str
    citations: list[CitationOut]


app = FastAPI(title="Policy Q&A Assistant")

# CORS_ORIGINS="*" is fine for a demo; restrict to known front-end origins in production.
origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]
app.add_middleware(
    CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"]
)


@lru_cache
def get_service() -> QAService:
    retriever = Retriever(load_chunks(POLICY_DIR))
    return QAService(retriever, build_llm_from_env())


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        result = get_service().ask(req.question)
    except Exception:
        # Log details server-side; never leak keys or stack traces to the client.
        logger.exception("Failed to answer question")
        raise HTTPException(status_code=502, detail="The assistant failed to produce an answer.")
    return AskResponse(
        answered=result.answered,
        answer=result.answer,
        citations=[CitationOut(source=c.source, section=c.section) for c in result.citations],
    )
