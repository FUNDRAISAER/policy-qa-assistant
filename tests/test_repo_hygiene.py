import csv
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KEY_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"LLM_API_KEY[ \t]*=[ \t]*(?!your|<|\r|\n|$)\S+"),
]
OUTCOMES = {"correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"}
CSV_COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=True,
    ).stdout


def tracked() -> list[Path]:
    return [ROOT / p for p in git("ls-files").splitlines() if p.strip()]


def test_env_file_is_not_tracked():
    assert ".env" not in [p.name for p in tracked()]


def test_env_example_is_tracked_and_lists_settings():
    assert ROOT / ".env.example" in tracked()
    text = (ROOT / ".env.example").read_text(encoding="utf-8-sig")
    for key in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "PORT"):
        assert re.search(rf"^{key}=", text, re.M), f"{key} missing from .env.example"


def test_no_secrets_in_tracked_files():
    me = Path(__file__).resolve()
    for path in tracked():
        if path.resolve() == me or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in KEY_PATTERNS:
            assert not pattern.search(text), f"possible secret in {path.name}"


def test_git_history_never_contained_env_file_or_keys():
    names = git("log", "--all", "--name-only", "--pretty=format:").splitlines()
    assert ".env" not in [Path(n).name for n in names if n.strip()]
    history = git("log", "--all", "-p")
    for pattern in KEY_PATTERNS:
        assert not pattern.search(history), f"possible secret in git history ({pattern.pattern})"


def test_policy_documents_are_committed():
    policies = [p for p in tracked() if p.parent == ROOT / "data" / "policies" and p.suffix == ".md"]
    assert len(policies) == 10


def test_requirements_is_not_utf16():
    # `pip freeze > requirements.txt` in Windows PowerShell 5 writes UTF-16.
    raw = (ROOT / "requirements.txt").read_bytes()
    assert raw[:2] not in (b"\xff\xfe", b"\xfe\xff"), "requirements.txt is UTF-16; regenerate it as UTF-8"


def test_requirements_cover_dependencies():
    raw = (ROOT / "requirements.txt").read_bytes()
    text = (raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig"))
    text = text.lower().replace("_", "-")
    for name in ("fastapi", "uvicorn", "scikit-learn", "python-dotenv", "anthropic", "openai", "pytest"):
        assert re.search(rf"^{name}==", text, re.M), f"{name} missing from requirements.txt"


def test_results_csv_matches_contract():
    path = ROOT / "results.csv"
    assert path.exists(), "results.csv missing from the repo root"
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 15
    for row in rows:
        assert row["outcome"] in OUTCOMES, f"row {row['id']}: bad outcome {row['outcome']!r}"
        if row["outcome"] not in {"correct", "correct_refusal"}:
            assert row["notes"].strip(), f"row {row['id']}: failures need an explanation in notes"
        if row["answered"] == "true":
            assert row["citations"], f"row {row['id']}: answered but no citations"
            for item in row["citations"].split(";"):
                assert re.fullmatch(r"[\w\-]+#\d+", item), f"row {row['id']}: bad citation {item!r}"
        else:
            assert row["citations"] == ""


def test_readme_covers_required_topics():
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for topic in ("setup", "models used", "chunk", "refus", "embedding"):
        assert topic in text, f"README should mention '{topic}'"
    assert re.search(r"\d+\s*/\s*\d+", text), "README should give summary counts"