import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str   # file name, e.g. "04_business_travel_policy.md"
    title: str    # e.g. "Business Travel Policy"
    section: str  # full heading, e.g. "4. Accommodation"
    text: str     # title + heading + body: what retrieval searches
    body: str     # section text exactly as in the file: what quotes come from

    @property
    def doc_id(self) -> str:
        return self.source.removesuffix(".md")

    @property
    def section_no(self) -> str:
        match = re.match(r"\s*(\d+)", self.section)
        return match.group(1) if match else self.section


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
        body = body.strip()
        text = f"{title} - {heading}\n{body}"
        chunks.append(Chunk(source=source, title=title, section=heading, text=text, body=body))
    return chunks