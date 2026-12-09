"""Write small text PDFs with no extra dependency (fixtures and tests). Not a general PDF library.

    write_pdf("refund.pdf", pages=[["1.1 Scope. ...", "1.2 ..."], [...]], meta={"DocId": "REF", "Version": "3"})

Each page is a list of paragraphs; long paragraphs are wrapped. Text is real text (Helvetica), so pypdf can
extract it page by page, which is the point: scanned PDFs need OCR and are outside these projects.
"""
from __future__ import annotations

import textwrap


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _page_stream(title: str, paragraphs: list[str], page_no: int) -> bytes:
    lines = [("F2", 13, title), ("F1", 10, "")]
    for p in paragraphs:
        for ln in textwrap.wrap(p, 92):
            lines.append(("F1", 10, ln))
        lines.append(("F1", 10, ""))
    out, y = ["BT"], 790
    for font, size, text in lines:
        y -= size + 5
        out.append(f"/{font} {size} Tf 1 0 0 1 56 {y} Tm ({_esc(text.encode('latin-1', 'replace').decode('latin-1'))}) Tj")
    out.append(f"/F1 8 Tf 1 0 0 1 56 40 Tm (Page {page_no}) Tj")
    out.append("ET")
    return "\n".join(out).encode("latin-1", "replace")


def write_pdf(path, pages: list[list[str]], title: str = "", meta: dict | None = None) -> None:
    objs: list[bytes] = []

    def add(b: bytes) -> int:
        objs.append(b)
        return len(objs)

    f1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    pages_id = len(objs) + 1 + 2 * len(pages)          # reserved after the page objects
    kids = []
    for i, paras in enumerate(pages, 1):
        s = _page_stream(title, paras, i)
        c = add(b"<< /Length %d >>\nstream\n" % len(s) + s + b"\nendstream")
        kids.append(add(f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 595 842] /Contents {c} 0 R "
                        f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R >> >> >>".encode()))
    assert add(f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()) \
        == pages_id
    info = {"Title": title, **(meta or {})}
    info_id = add(("<< " + " ".join(f"/{k} ({_esc(str(v))})" for k, v in info.items()) + " >>").encode("latin-1"))
    root = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())
    buf, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offsets.append(len(buf))
        buf += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(buf)
    buf += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    buf += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    buf += f"trailer\n<< /Size {len(objs) + 1} /Root {root} 0 R /Info {info_id} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    with open(path, "wb") as fh:
        fh.write(bytes(buf))
