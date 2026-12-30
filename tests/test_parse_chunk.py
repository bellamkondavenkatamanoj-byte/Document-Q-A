import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

from app.chunk import chunk
from app.parse import Unit, demote_list_items, is_heading, lines_to_units, parse, split_sentences


@pytest.fixture
def policy_pdf(tmp_path):
    path = tmp_path / "policy.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    topics = ["Waiting periods", "Limits", "Exclusions", "Claims", "Renewal"]
    for page, topic in enumerate(topics, 1):
        c.drawString(50, 810, "Acme Health Policy 2024")
        c.drawString(50, 770, f"{page}. {topic}")
        c.drawString(50, 750, f"{topic} clause: hospitali-")
        c.drawString(50, 735, f"sation is covered under {topic.lower()}.")
        if page == 2:
            t = Table([["Illness", "Limit"], ["Cataract", "Rs. 40,000"], ["Hernia", "Rs. 60,000"]])
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)]))
            t.wrapOn(c, 400, 200)
            t.drawOn(c, 50, 600)
            c.drawString(50, 560, "Text below the table.")
        c.drawString(280, 30, f"Page {page} of 5")
        c.showPage()
    c.save()
    return path


def test_pdf(policy_pdf):
    units, pages = parse(policy_pdf)
    assert pages == 5
    text = " ".join(u.text for u in units)
    assert "Acme Health Policy" not in text and "of 5" not in text  # running header and footer
    assert "hospitalisation is covered under renewal." in text
    page2 = [(u.kind, u.text) for u in units if u.page == 2]
    assert ("heading", "2. Limits") in page2
    rows = [t for k, t in page2 if k == "table"]
    assert rows == ["| Illness | Limit |", "| Cataract | Rs. 40,000 |", "| Hernia | Rs. 60,000 |"]
    assert page2[-1] == ("text", "Text below the table.")
    assert sum("Cataract" in t for _, t in page2) == 1  # a table is not repeated as loose text


def test_sentences_keep_abbreviations_whole():
    assert split_sentences("Pay Rs. 5,000 now. See No. 4 below. Done!") == [
        "Pay Rs. 5,000 now.",
        "See No. 4 below.",
        "Done!",
    ]


@pytest.mark.parametrize("line,expected", [
    ("4.2 Exclusions", True), ("SECTION C - BENEFITS", True), ("Chapter III Eligibility", True),
    ("The insurer shall pay the claim", False), ("2. The bank shall refund the amount.", False),
])  # fmt: skip
def test_headings(line, expected):
    assert is_heading(line) is expected


def test_list_items_stay_separate():
    units = lines_to_units(["Documents needed:", "(a) identity proof", "and address proof", "(b) land record"], 1)
    assert [u.text for u in units] == ["Documents needed:", "(a) identity proof and address proof", "(b) land record"]


def test_split_table_repeats_header():
    rows = [Unit(1, "table", "| Plan | Premium |")] + [Unit(1, "table", f"| Plan {i} | {i} |") for i in range(60)]
    chunks = chunk(rows, size=300, overlap=50)
    assert len(chunks) > 2
    assert all(c.segments[0][1] == "| Plan | Premium |" for c in chunks)


def test_chunks_lose_nothing_and_respect_size():
    units = [Unit(i // 5 + 1, "text", f"Sentence number {i} about rule {i}.") for i in range(100)]
    units.append(Unit(21, "text", "x" * 2000))
    chunks = chunk(units, size=400, overlap=80)
    joined = "\n".join(c.content for c in chunks)
    assert all(u.text in joined for u in units[:-1])
    assert joined.count("x") == 2000
    assert all(len(c.content) <= 480 for c in chunks)


def test_html(tmp_path):
    path = tmp_path / "a.html"
    path.write_text(
        "<nav>menu</nav><h2>Eligibility</h2><ul><li><p>Farmers only.</p></li></ul>"
        "<table><tr><th>Year</th><th>Amount</th></tr><tr><td>1</td><td><p>6000</p></td></tr></table>"
    )
    assert [u.text for u in parse(path)[0]] == ["Eligibility", "Farmers only.", "| Year | Amount |", "| 1 | 6000 |"]


def test_unknown_type(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        parse(tmp_path / "a.exe")


def test_html_layout_table_is_not_duplicated(tmp_path):
    path = tmp_path / "a.html"
    path.write_text(
        "<table><tr><td><table><tr><td><p class='head'>Liability</p><p>Report within 5 days.</p>Bare text."
        "<table><tr><td>Days</td><td>Limit</td></tr><tr><td>5</td><td>Zero</td></tr></table>"
        "</td></tr></table></td></tr></table><div>In a div<!-- hidden --></div>"
    )
    got = [(u.kind, u.text) for u in parse(path)[0]]
    assert got == [
        ("heading", "Liability"),
        ("text", "Report within 5 days."),
        ("text", "Bare text."),
        ("table", "| Days | Limit |"),
        ("table", "| 5 | Zero |"),
        ("text", "In a div"),
    ]


def test_numbered_list_is_not_a_run_of_headings():
    texts = ["6. Waiting Period", "Applies as follows.", "7. Hernia", "8. Hydrocele", "Done.", "7. Exclusions", "None."]
    units = [
        Unit(1, "heading" if t[0].isdigit() else "text", t) for t in ["1. A", "x", "3. B", "y", "5. C", "z", *texts]
    ]
    assert [u.text for u in demote_list_items(units) if u.kind == "heading"][-2:] == [
        "6. Waiting Period",
        "7. Exclusions",
    ]


def test_two_columns(tmp_path):
    path = tmp_path / "cols.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    for i in range(30):
        c.drawString(40, 780 - i * 20, f"left line {i} of the first column")
        c.drawString(320, 780 - i * 20, f"right line {i} of the second column")
    c.save()
    text = " ".join(u.text for u in parse(path)[0])
    assert text.index("left line 29") < text.index("right line 0")
