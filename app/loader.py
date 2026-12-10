import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str   # file name, used for citations
    title: str    # e.g. "Annual Leave Policy"
    section: str  # e.g. "5. Carrying over leave"
    text: str


def load_chunks(policy_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(policy_dir.glob("*.md")):
        # explicit utf-8: Windows defaults to cp1252 and the docs contain "·"
        raw = path.read_text(encoding="utf-8")
        chunks.extend(_split_document(path.name, raw))
    return chunks


def _split_document(source: str, raw: str) -> list[Chunk]:
    parts = re.split(r"^## ", raw, flags=re.MULTILINE)
    header, sections = parts[0], parts[1:]

    title_match = re.search(r"^# (.+)$", header, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else source

    chunks = []
    for section in sections:
        heading, _, body = section.partition("\n")
        heading = heading.strip()
        # title + heading are included in the text so they help retrieval
        text = f"{title} - {heading}\n{body.strip()}"
        chunks.append(Chunk(source=source, title=title, section=heading, text=text))
    return chunks
