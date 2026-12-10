import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.loader import load_chunks
from app.retriever import Retriever

chunks = load_chunks(Path("data/policies"))
print(f"Loaded {len(chunks)} chunks")
retriever = Retriever(chunks)

for q in [
    "How many days of annual leave do I get?",
    "Can I expense alcohol at a client dinner?",
    "What is the dress code?",
]:
    print(f"\nQ: {q}")
    for chunk, score in retriever.search(q, k=3):
        print(f"  {score:.2f}  {chunk.source} > {chunk.section}")
