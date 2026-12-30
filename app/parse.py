"""Turn messy files into a flat list of Units: (page, kind, text).

PDFs are the hard case. Running headers and footers are dropped, wrapped lines are
rejoined into sentences, ruled tables become pipe rows, and pages with no text layer
go through OCR when tesseract is installed.
"""

import logging
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SUFFIXES = {".pdf", ".html", ".htm", ".docx", ".txt", ".md"}

HEADING = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[A-Z][^.;:]{2,70}"  # 4.2 Waiting periods
    r"|[A-Z][A-Z0-9 ,&/()'’\-]{5,90})$"  # ALL CAPS LINE
)
KEYWORD_HEADING = re.compile(
    r"^(?:chapter|section|part|annex(?:ure)?|schedule|appendix|article)\s+(?:\d+|[ivxlc]+)\b[^.;]{0,90}$",
    re.IGNORECASE,
)
LIST_ITEM = re.compile(r"^(?:[•●▪■\-–*]\s|\(?(?:\d{1,3}|[a-z]|[ivx]{1,5})[.)]\s|\d{1,2}(?:\.\d{1,2})+\.?\s)")
ABBREV = re.compile(
    r"(?:\b(?:Rs|No|Nos|Sr|Mr|Mrs|Ms|Dr|viz|vs|etc|e\.g|i\.e|Ltd|Co|Sec|Cl|Art|para|approx)\.|^\W*\w{1,4}\.)$", re.I
)


@dataclass
class Unit:
    page: int
    kind: str  # "heading" | "text" | "table"
    text: str


def is_heading(line: str) -> bool:
    return bool(HEADING.match(line) or KEYWORD_HEADING.match(line)) and not line.endswith((",", ";"))


def split_sentences(text: str) -> list[str]:
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?;])\s+(?=[A-Z(\"“\d])", text):
        if not ABBREV.search(text[start : m.start()]):
            out.append(text[start : m.start()])
            start = m.end()
    out.append(text[start:])
    return [s.strip() for s in out if s.strip()]


def lines_to_units(lines: list[str], page: int) -> list[Unit]:
    """Rejoin wrapped lines into paragraphs, then split those into sentences."""
    units: list[Unit] = []
    para = ""

    def flush():
        nonlocal para
        units.extend(Unit(page, "text", s) for s in split_sentences(para))
        para = ""

    for raw in lines:
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            flush()
        elif is_heading(line):
            flush()
            units.append(Unit(page, "heading", line))
        elif LIST_ITEM.match(line):
            flush()
            para = line
        elif re.search(r"[a-z]-$", para) and line[0].islower():
            para = para[:-1] + line  # word hyphenated across a line break
        else:
            para = f"{para} {line}".strip()
    flush()
    return units


def table_rows(table: list[list[str | None]]) -> list[str]:
    rows = []
    for row in table:
        cells = [re.sub(r"\s+", " ", c or "").strip() for c in row]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    return rows


def running_lines(pages: list[list[str]]) -> set[str]:
    """Header/footer lines: same text (digits masked) at the edge of many pages."""
    if len(pages) < 4:
        return set()
    seen = Counter()
    for lines in pages:
        seen.update({mask(x) for x in lines[:10] + lines[-10:]})
    return {m for m, n in seen.items() if n >= max(3, len(pages) * 0.4)}


def mask(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line)).strip().lower()


def ocr(page) -> list[str]:
    if not shutil.which("tesseract"):
        log.warning("page %d has no text layer and tesseract is not installed; skipped", page.page_number)
        return []
    import pytesseract

    return pytesseract.image_to_string(page.to_image(resolution=300).original).splitlines()


def is_data_table(table: list[list[str | None]]) -> bool:
    """Page borders and two-column layouts are also drawn as boxes; those hold essays, not cells."""
    longest = max((len(c or "") for row in table for c in row), default=0)
    return len(table) >= 2 and len(table[0]) >= 2 and longest < 1500


def gutter(page, tables: list[tuple[tuple, list]]) -> float | None:
    """The x position between two text columns, or None for an ordinary page."""
    words = page.extract_words(x_tolerance=1.5)
    if len(words) < 150:
        return None
    x0, _, x1, _ = page.bbox
    width = x1 - x0
    crossing, x = min(
        (sum(w["x0"] < x < w["x1"] for w in words), abs(step - 50), x)
        for step in range(42, 59)
        for x in [x0 + width * step / 100]
    )[::2]
    left = sum(w["x1"] <= x for w in words) / len(words)
    spanned = any(box[0] < x < box[2] for box, _ in tables)
    return x if crossing <= 0.01 * len(words) and 0.3 < left < 0.7 and not spanned else None


def read_region(region, tables: list[tuple[tuple, list]]) -> list[tuple[str, list[str]]]:
    """Text and tables of one page or column, top to bottom."""
    blocks: list[tuple[str, list[str]]] = []
    x0, y, x1, bottom = region.bbox
    for box, data in sorted(tables, key=lambda t: t[0][1]):
        if box[1] < y - 1:
            continue  # overlaps the table above it
        if box[1] - y > 2:
            blocks.append(("text", text_lines(region.crop((x0, y, x1, box[1])))))
        blocks.append(("table", table_rows(data)))
        y = min(box[3], bottom)
    if bottom - y > 2:
        blocks.append(("text", text_lines(region.crop((x0, y, x1, bottom)))))
    return blocks


def read_page(page) -> list[tuple[str, list[str]]]:
    if len(page.chars) < 20 and page.images:
        return [("text", ocr(page))]
    tables = [(t.bbox, data) for t in page.find_tables() if is_data_table(data := t.extract())]
    x = gutter(page, tables)
    if x is None:
        return read_region(page, tables)
    x0, top, x1, bottom = page.bbox
    return read_region(page.crop((x0, top, x, bottom)), [t for t in tables if t[0][2] <= x]) + read_region(
        page.crop((x, top, x1, bottom)), [t for t in tables if t[0][0] >= x]
    )


def parse_pdf(path: Path) -> tuple[list[Unit], int]:
    import pdfplumber

    # Each page is a list of blocks in reading order: ("text", lines) or ("table", rows).
    pages: list[list[tuple[str, list[str]]]] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            pages.append(read_page(page))
            page.close()  # frees the page cache; long PDFs otherwise use gigabytes

    noise = running_lines([[x for k, ls in p if k == "text" for x in ls] for p in pages])
    units: list[Unit] = []
    for number, blocks in enumerate(pages, 1):
        for kind, lines in blocks:
            if kind == "table":
                units.extend(Unit(number, "table", r) for r in lines)
            else:
                keep = [x for x in lines if mask(x) not in noise and not re.fullmatch(r"\W*(page\s*)?\d+\W*", x, re.I)]
                units.extend(lines_to_units(keep, number))
    return demote_list_items(units), len(pages)


def demote_list_items(units: list[Unit]) -> list[Unit]:
    """ "9. Cataract" inside a list of illnesses looks like "9. Claims procedure". Tell them apart:
    list items sit next to another item, and their numbers do not continue the chapter count."""

    def number(i: int) -> int | None:
        m = re.match(r"(\d{1,2})\.?\s", units[i].text) if 0 <= i < len(units) else None
        return int(m[1]) if m else None

    chapter = 0
    for i, u in enumerate(units):
        n = number(i)
        if u.kind != "heading" or n is None:
            continue
        in_list = number(i - 1) == n - 1 or number(i + 1) == n + 1
        if in_list or not chapter <= n <= chapter + 2:
            u.kind = "text"
        else:
            chapter = n
    return units


def text_lines(region) -> list[str]:
    return (region.extract_text(x_tolerance=1.5) or "").splitlines()


BLOCK_TAGS = set(
    "address article aside blockquote body center dd div dl dt figcaption figure form h1 h2 h3 h4 h5 h6 hr li main "
    "ol p pre section table tbody td tfoot th thead tr ul br".split()
)


def parse_html(path: Path) -> list[Unit]:
    """Walk the tree, breaking text at block tags, so text in bare <div>s and layout tables is kept."""
    from bs4 import BeautifulSoup, NavigableString, Tag
    from bs4.element import PreformattedString

    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "head"]):
        tag.decompose()
    units: list[Unit] = []
    buffer: list[str] = []

    def flush(heading: bool = False):
        text = re.sub(r"\s+", " ", "".join(buffer)).strip()
        buffer.clear()
        if 3 < len(text) < 160 and "___" not in text and (heading or is_heading(text)):
            units.append(Unit(1, "heading", text))
        else:
            units.extend(Unit(1, "text", s) for s in split_sentences(text))

    def walk(node: Tag):
        for child in node.children:
            if isinstance(child, NavigableString):
                if not isinstance(child, PreformattedString):  # comments, doctypes
                    buffer.append(child)
            elif child.name == "table" and (rows := data_table(child)):
                flush()
                units.extend(Unit(1, "table", r) for r in rows)
            elif child.name in BLOCK_TAGS:
                flush()
                walk(child)
                flush(bool(re.fullmatch("h[1-6]", child.name)) or "head" in child.get("class", []))
            else:
                walk(child)

    walk(soup)
    flush()
    return units


def data_table(table) -> list[str] | None:
    """Rows of a real table, or None if the table only positions other content."""
    if table.find("table"):
        return None
    data = [[c.get_text(" ") for c in tr.find_all(["td", "th"])] for tr in table.find_all("tr")]
    if max(map(len, data), default=0) < 2 or any(len(c) > 1500 for row in data for c in row):
        return None
    return table_rows(data)


def parse_docx(path: Path) -> list[Unit]:
    import docx
    from docx.table import Table

    units: list[Unit] = []
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            data = [[c.text for c in row.cells] for row in block.rows]
            units.extend(Unit(1, "table", r) for r in table_rows(data))
        elif block.text.strip() and block.style.name.startswith(("Heading", "Title")):
            units.append(Unit(1, "heading", block.text.strip()))
        else:
            units.extend(lines_to_units(block.text.splitlines(), 1))
    return units


def parse(path: Path) -> tuple[list[Unit], int]:
    """Return (units, page count). Formats without fixed pages count as one page."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in {".html", ".htm"}:
        return parse_html(path), 1
    if suffix == ".docx":
        return parse_docx(path), 1
    if suffix in {".txt", ".md"}:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        units: list[Unit] = []
        for line_group in _split_markdown(lines):
            units.extend(line_group)
        return units, 1
    raise ValueError(f"unsupported file type: {suffix or path.name}")


def _split_markdown(lines: list[str]):
    buffer: list[str] = []
    for line in lines:
        if m := re.match(r"^#{1,6}\s+(.+)", line):
            yield lines_to_units(buffer, 1)
            buffer = []
            yield [Unit(1, "heading", m[1].strip())]
        else:
            buffer.append(line)
    yield lines_to_units(buffer, 1)
