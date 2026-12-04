"""Submission-format checks: SUBMISSION.md template and word limit, README one-command run,
and every number quoted in SUBMISSION's benchmark section traceable to a committed report."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
SECTIONS = [
    "1. Problem Definition",
    "2. Solution Approach with usecase",
    "3. User Interface Design",
    "4. System Architecture & Technical Approach",
    "5. Invariants, Concurrency & Edge Conditions",
    "6. Empirical Benchmarks & Performance Metrics",
    "7. Trade-Off Analysis & Scalability Limits",
    "8. AI Assistance Audit Log",
]


def _submission() -> str:
    return (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")


def _body(md: str) -> str:
    return md[md.index("## 1."):]


def test_submission_word_limit():
    words = re.findall(r"\S+", _submission())  # whole file, header included
    assert len(words) <= 800, len(words)


def test_submission_has_template_header_and_sections():
    md = _submission()
    for field in ("Submission Header:", "Candidate Name:", "Institution & Roll Identifier:", "GitHub Repository Link:", "Target Commit Hash:"):
        assert field in md, field
    pos = [md.index(f"## {s}") for s in SECTIONS]
    assert pos == sorted(pos)


def test_readme_one_command_run():
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "make run" in md
    assert re.search(r"^docker run .*bondval", md, re.M)


def test_benchmark_numbers_are_traceable():
    md = _submission()
    sec = md[md.index("## 6."):md.index("## 7.")]
    sources = "".join((ROOT / p).read_text(encoding="utf-8") for p in ("docs/results/full/report.md", "docs/benchmarks.md"))
    sources = sources.replace(",", "")
    nums = set(re.findall(r"(?<![\w.])\d[\d,]*\.\d+|(?<![\w.])\d{1,3}(?:,\d{3})+", sec))
    missing = [n for n in nums if n.replace(",", "") not in sources]
    assert not missing, missing


def test_every_dependency_is_pinned_exactly():
    import tomllib

    py = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = py["project"]["dependencies"] + py["dependency-groups"]["dev"] + py["build-system"]["requires"]
    loose = [d for d in deps if "==" not in d]
    assert not loose, loose
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^FROM python:\d+\.\d+\.\d+-slim-bookworm", docker, re.M)
    assert "uv:0.10.9" in docker and "--frozen" in docker
