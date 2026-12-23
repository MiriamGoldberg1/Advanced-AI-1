"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:
    sections = []                 # רשימה של (כותרת, שורות)
    heading, lines = None, []     # None = החלק שלפני הכותרת הראשונה

    for line in doc.text.splitlines():
        if line.startswith("## "):            # התחלת חלק חדש
            sections.append((heading, lines))  # שומרים את החלק הקודם
            heading, lines = line[3:].strip(), []
        elif line.startswith("# "):           # שורת שם המסמך: מדלגים
            continue
        else:
            lines.append(line)
    sections.append((heading, lines))          # שומרים את החלק האחרון

    chunks = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:                           # חלק ריק: לא יוצרים קטע
            continue
        path = doc.title if heading is None else f"{doc.title} › {heading}"
        meta = dict(doc.meta)
        meta["section"] = heading or ""
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, f"{path}\n{body}", meta))
    return chunks