from dataclasses import dataclass, field

from .config import settings
from .parse import Unit


@dataclass
class Chunk:
    section: str
    segments: list[tuple[int, str]] = field(default_factory=list)

    @property
    def content(self) -> str:
        return "\n".join(text for _, text in self.segments)


def chunk(units: list[Unit], size: int = settings.chunk_chars, overlap: int = settings.chunk_overlap) -> list[Chunk]:
    """Pack whole sentences and table rows into chunks of about `size` characters.

    - A heading starts a new chunk once the current one is a third full.
    - Neighbouring chunks share up to `overlap` characters of whole sentences.
    - A table that spans chunks repeats its header row, so its figures keep their labels.
    """
    chunks: list[Chunk] = []
    section = ""
    current = Chunk("")
    length = 0
    header: tuple[int, str] | None = None

    def add(page: int, text: str):
        nonlocal length
        current.segments.append((page, text))
        length += len(text) + 1

    def close(carry: list[tuple[int, str]]):
        nonlocal current, length
        if current.segments:
            chunks.append(current)
        current, length = Chunk(section), 0
        for seg in carry:
            add(*seg)

    def tail() -> list[tuple[int, str]]:
        kept, total = [], 0
        for seg in reversed(current.segments):
            total += len(seg[1])
            if total > overlap:
                break
            kept.insert(0, seg)
        return kept

    for unit in units:
        if unit.kind == "heading":
            header = None
            section = unit.text
            if length > size / 3:
                close([])
            elif not current.segments:
                current.section = section
        for piece in _hard_split(unit.text, size):
            if length and length + len(piece) > size:
                close([header] if unit.kind == "table" and header and header[1] else tail())
            add(unit.page, piece)
        if unit.kind != "table":
            header = None
        elif header is None:
            header = (unit.page, unit.text)
            if len(unit.text) > size / 4:
                header = (unit.page, "")  # too long to repeat; not really a header
    close([])
    # A chunk that is only headings carries no answer.
    return [c for c in chunks if len(c.content) > 40]


def _hard_split(text: str, size: int) -> list[str]:
    pieces = []
    while len(text) > size:
        cut = text.rfind(" ", 0, size)
        cut = cut if cut > 0 else size
        pieces.append(text[:cut])
        text = text[cut:].strip()
    return [*pieces, text]
