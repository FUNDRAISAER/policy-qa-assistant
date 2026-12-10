import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.loader import load_chunks
from app.retriever import Retriever

retriever = Retriever(load_chunks(Path("data/policies")))
for question in sys.argv[1:]:
    print(f"\nQ: {question}")
    for rank, (chunk, score) in enumerate(retriever.search(question, k=10), start=1):
        print(f"  {rank:2}  {score:.2f}  {chunk.source} > {chunk.section}")