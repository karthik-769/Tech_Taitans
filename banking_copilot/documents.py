from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Passage:
    id: str
    text: str
    source: str
    page: int | None = None
    section: str | None = None

    def metadata(self) -> dict:
        return {"source": self.source, "page": self.page or 0, "section": self.section or ""}


def _chunk(text: str, source: str, page: int | None = None, section: str | None = None, limit: int = 110) -> list[Passage]:
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    passages, buffer = [], []
    for paragraph in paragraphs:
        if len(" ".join(buffer + [paragraph]).split()) > limit and buffer:
            body = " ".join(buffer)
            pid = hashlib.sha1(f"{source}|{page}|{section}|{body}".encode()).hexdigest()
            passages.append(Passage(pid, body, source, page, section))
            buffer = []
        buffer.append(paragraph)
    if buffer:
        body = " ".join(buffer)
        pid = hashlib.sha1(f"{source}|{page}|{section}|{body}".encode()).hexdigest()
        passages.append(Passage(pid, body, source, page, section))
    return passages


def load_passages(folder: Path) -> tuple[list[Passage], list[str]]:
    passages, warnings = [], []
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() in {".md", ".txt"}:
            content = path.read_text(encoding="utf-8", errors="replace")
            section, current = path.stem, []
            for line in content.splitlines():
                heading = re.match(r"^#{1,6}\s+(.+)", line)
                if heading:
                    if current:
                        passages.extend(_chunk("\n\n".join(current), path.name, section=section))
                        current = []
                    section = heading.group(1).strip()
                else:
                    current.append(line)
            if current:
                passages.extend(_chunk("\n\n".join(current), path.name, section=section))
        elif path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader

                for page_no, page in enumerate(PdfReader(str(path)).pages, 1):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        passages.extend(_chunk(page_text, path.name, page=page_no))
            except Exception as exc:
                warnings.append(f"Could not read {path.name}: {exc}")
        else:
            warnings.append(f"Skipped unsupported file: {path.name}")
    return passages, warnings


def citation(passage: Passage) -> str:
    if passage.page:
        return f"{passage.source}, p. {passage.page}"
    return f"{passage.source} — {passage.section}" if passage.section else passage.source
