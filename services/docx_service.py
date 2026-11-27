"""
services/docx_service.py

Versión Word (.docx) del informe técnico del requerimiento ("Especificaciones
técnicas"). Mismo contenido y misma estructura visual que el PDF de
pdf_service.py -- encabezado con logos y línea azul marino, franja de datos
(fecha, referencia, categoría, compras), un bloque por compra (número,
nombre, cantidad, descripción, tabla de características en dos columnas,
"Sin exigencia") y pie con "Página x de y" -- pero editable, para quien
necesite ajustar el texto antes de publicarlo.

Reutiliza de pdf_service todo lo que define el contenido (formato de
valores, atributos presentes/libres, título de respaldo, fecha en español),
así ambos formatos dicen exactamente lo mismo.

Tipografía: Arial. Inter (la del PDF) no viene instalada en los equipos de
los usuarios y Word no la incrusta; Arial se ve igual en Windows, macOS y
LibreOffice (Liberation Sans es métricamente compatible).
"""

import datetime
import io
import os
from typing import Any, Dict, List, Optional

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, Emu, RGBColor

from services import pdf_service as P

FONT = "Arial"

NAVY = "0A2D5E"
ACCENT = "1E6CC5"
LABEL_BLUE = "0F3D78"
INK = "0F172A"
BODY = "1E293B"
MUTED = "475569"
FAINT = "64748B"
RULE = "D9E0EA"
RULE_SOFT = "E3E8EF"
TINT = "F6F9FD"

PAGE_W = Cm(21.0)
MARGIN = Cm(1.7)
CONTENT_W = PAGE_W - 2 * MARGIN

_LOGOS = P._LOGOS


# ─── Utilidades de formato (python-docx no expone bordes/sombreado/tracking) ───

def _rgb(hex_: str) -> RGBColor:
    return RGBColor.from_string(hex_)


def _run(par, text: str, size: float = 9.75, color: str = INK, bold: bool = False,
         tracking: Optional[float] = None, upper: bool = False):
    r = par.add_run(text.upper() if upper else text)
    r.font.name = FONT
    r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    r.font.size = Pt(size)
    r.font.color.rgb = _rgb(color)
    r.font.bold = bold
    if tracking:
        sp = OxmlElement("w:spacing")
        sp.set(qn("w:val"), str(int(tracking * 20)))  # en veinteavos de punto
        r._element.rPr.append(sp)
    return r


def _par_fmt(par, before: float = 0, after: float = 0, line: Optional[float] = None, align=None, keep_next: bool = False):
    pf = par.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if line:
        pf.line_spacing = line
    if align is not None:
        par.alignment = align
    if keep_next:
        pf.keep_with_next = True
    return par


def _tiny(par):
    """Párrafo de alto mínimo (marca de párrafo de 1 pt)."""
    _par_fmt(par, line=1.0)
    par.paragraph_format.line_spacing = Pt(1)
    pPr = par._p.get_or_add_pPr()
    rPr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "2"); rPr.append(sz)
    pPr.append(rPr)


def _par_border(par, side: str, color: str, size_eighths: int, space: int = 0):
    pPr = par._p.get_or_add_pPr()
    bdr = pPr.find(qn("w:pBdr"))
    if bdr is None:
        bdr = OxmlElement("w:pBdr")
        pPr.append(bdr)
    el = OxmlElement(f"w:{side}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size_eighths))
    el.set(qn("w:space"), str(space))
    el.set(qn("w:color"), color)
    bdr.append(el)


def _cell_borders(cell, **sides):
    """sides: top/bottom/left/right = (color, size_eighths) o None (sin borde)."""
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        spec = sides.get(side)
        if spec:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(spec[1]))
            el.set(qn("w:color"), spec[0])
        else:
            el.set(qn("w:val"), "nil")
        borders.append(el)


def _cell_shade(cell, fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _cell_margins(cell, top=0, bottom=0, left=0, right=0):
    """Márgenes internos en puntos."""
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("start", left), ("end", right), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(int(val * 20)))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcPr.append(mar)


def _table_no_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)


def _table_fixed(table, widths: List[Emu]):
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for row in table.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = w
    for i, w in enumerate(widths):
        table.columns[i].width = w


def _row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    trPr.append(el)


def _cell_text(cell, text: str, **kw):
    par = cell.paragraphs[0]
    _par_fmt(par, line=1.15, align=kw.pop("align", None))
    _run(par, text, **kw)
    return par


def _field(par, instr: str, size: float, color: str, bold: bool = False):
    """Campo de Word (PAGE / NUMPAGES): se actualiza solo al abrir/imprimir."""
    r = _run(par, "", size=size, color=color, bold=bold)
    for kind, text in (("begin", None), ("instr", instr), ("separate", None), ("text", "1"), ("end", None)):
        if kind == "instr":
            t = OxmlElement("w:instrText")
            t.set(qn("xml:space"), "preserve")
            t.text = f" {text} "
            r._element.append(t)
        elif kind == "text":
            t = OxmlElement("w:t")
            t.text = text
            r._element.append(t)
        else:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            r._element.append(fc)


# ─── Encabezado y pie ───────────────────────────────────────────────────────

def _logo_run(par, name: str, height_cm: float):
    par.add_run().add_picture(os.path.join(_LOGOS, name), height=Cm(height_cm))


def _first_header(section):
    hdr = section.first_page_header
    hdr.is_linked_to_previous = False
    t = hdr.add_table(rows=1, cols=2, width=CONTENT_W)
    _table_no_borders(t)
    _table_fixed(t, [Emu(int(CONTENT_W * 0.42)), Emu(int(CONTENT_W * 0.58))])
    left, right = t.rows[0].cells
    for c in (left, right):
        c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    lp = left.paragraphs[0]
    _par_fmt(lp)
    _logo_run(lp, "logo-chilecompra.png", 0.92)
    rp = right.paragraphs[0]
    _par_fmt(rp, align=WD_ALIGN_PARAGRAPH.RIGHT)
    for i, (name, h) in enumerate((("logo-OCP.png", 0.62), ("logo-UCBerkeley.png", 0.58), ("logo-uch2.png", 0.8))):
        if i:
            _run(rp, "   |   ", size=9, color=RULE)
        _logo_run(rp, name, h)
    # Línea azul marino bajo los logos (borde superior del documento)
    line = hdr.paragraphs[0] if hdr.paragraphs and not hdr.paragraphs[0].text else hdr.add_paragraph()
    hdr._element.append(line._p)  # que quede después de la tabla
    _par_fmt(line, before=6, after=0)
    _par_border(line, "bottom", NAVY, 18, 1)
    _run(line, "", size=2)


def _later_header(section, referencia: str):
    hdr = section.header
    hdr.is_linked_to_previous = False
    t = hdr.add_table(rows=1, cols=2, width=CONTENT_W)
    _table_no_borders(t)
    _table_fixed(t, [Emu(int(CONTENT_W * 0.4)), Emu(int(CONTENT_W * 0.6))])
    left, right = t.rows[0].cells
    for c in (left, right):
        c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    lp = left.paragraphs[0]
    _logo_run(lp, "logo-chilecompra.png", 0.7)
    rp = right.paragraphs[0]
    _par_fmt(rp, align=WD_ALIGN_PARAGRAPH.RIGHT)
    _run(rp, "Especificaciones técnicas · ", size=9, color=MUTED)
    _run(rp, referencia, size=9, color=LABEL_BLUE, bold=True)
    line = hdr.paragraphs[0] if hdr.paragraphs and not hdr.paragraphs[0].text else hdr.add_paragraph()
    hdr._element.append(line._p)
    _par_fmt(line, before=4, after=0)
    _par_border(line, "bottom", RULE, 6, 1)
    _run(line, "", size=2)


def _footer(footer):
    footer.is_linked_to_previous = False
    t = footer.add_table(rows=1, cols=2, width=CONTENT_W)
    _table_no_borders(t)
    _table_fixed(t, [Emu(int(CONTENT_W * 0.7)), Emu(int(CONTENT_W * 0.3))])
    left, right = t.rows[0].cells
    for c in (left, right):
        _cell_borders(c, top=(RULE, 6))
        _cell_margins(c, top=6)
    lp = left.paragraphs[0]
    _run(lp, "Documento generado por el Asistente IA · Compras Públicas", size=9, color=FAINT)
    rp = right.paragraphs[0]
    _par_fmt(rp, align=WD_ALIGN_PARAGRAPH.RIGHT)
    _run(rp, "Página ", size=9, color=LABEL_BLUE, bold=True)
    _field(rp, "PAGE", 9, LABEL_BLUE, True)
    _run(rp, " de ", size=9, color=LABEL_BLUE, bold=True)
    _field(rp, "NUMPAGES", 9, LABEL_BLUE, True)
    # El párrafo vacío que trae el pie va después de la tabla (Word exige
    # que el pie termine en párrafo) y con alto mínimo.
    if footer.paragraphs and not footer.paragraphs[0].text:
        tail = footer.paragraphs[0]
        footer._element.append(tail._p)
        _tiny(tail)


# ─── Piezas del cuerpo ──────────────────────────────────────────────────────

def _label(par, text: str, color: str = MUTED, size: float = 9):
    _run(par, text, size=size, color=color, bold=True, tracking=0.8, upper=True)


def _meta_strip(doc, fecha: str, referencia: str, categoria: str, n_items: int):
    cells = [("Fecha de emisión", fecha), ("Referencia", referencia), ("Categoría", categoria), ("Compras", str(n_items))]
    t = doc.add_table(rows=1, cols=4)
    _table_no_borders(t)
    widths = [0.35, 0.26, 0.24, 0.15]
    _table_fixed(t, [Emu(int(CONTENT_W * w)) for w in widths])
    for i, (label, value) in enumerate(cells):
        c = t.rows[0].cells[i]
        _cell_borders(c, top=(RULE, 6), bottom=(RULE, 6), left=(RULE, 6) if i else None)
        _cell_margins(c, top=8, bottom=8, left=0 if i == 0 else 12, right=8)
        p = c.paragraphs[0]
        _par_fmt(p, after=3)
        _run(p, label, size=8.5, color=MUTED, tracking=0.5, upper=True)
        p2 = c.add_paragraph()
        _par_fmt(p2)
        _run(p2, value, size=10.5, color=INK, bold=True)


def _title_row(doc, num: str, title: str, qty: Optional[int]):
    t = doc.add_table(rows=1, cols=3)
    _table_no_borders(t)
    # Ancho según el número ("Cantidad  5.000" no debe partirse en dos líneas)
    qty_w = Cm(1.95 + 0.24 * len(P._fmt_int(qty))) if qty else Cm(0.01)
    num_w = Cm(1.15)
    _table_fixed(t, [num_w, CONTENT_W - num_w - qty_w, qty_w])
    row = t.rows[0]
    _row_cant_split(row)
    a, b, c = row.cells
    for cell in (a, b, c):
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        _cell_margins(cell)
    _cell_text(a, num, size=19.5, color=ACCENT, bold=True)
    _cell_text(b, title, size=13.5, color=NAVY, bold=True)
    if qty:
        _cell_borders(c, top=(RULE, 6), bottom=(RULE, 6), left=(RULE, 6), right=(RULE, 6))
        _cell_margins(c, top=2, bottom=3, left=4, right=4)
        p = c.paragraphs[0]
        _par_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER)
        _run(p, "Cantidad  ", size=9, color=MUTED)
        _run(p, P._fmt_int(qty), size=10.5, color=INK, bold=True)
    # mantener el título pegado a lo que sigue
    for cell in row.cells:
        for p in cell.paragraphs:
            p.paragraph_format.keep_with_next = True


def _description_box(doc, text: str):
    t = doc.add_table(rows=1, cols=1)
    _table_no_borders(t)
    _table_fixed(t, [CONTENT_W])
    c = t.rows[0].cells[0]
    _row_cant_split(t.rows[0])
    _cell_shade(c, TINT)
    _cell_borders(c, top=(RULE, 6), bottom=(RULE, 6), left=(RULE, 6), right=(RULE, 6))
    _cell_margins(c, top=10, bottom=10, left=13, right=13)
    p = c.paragraphs[0]
    _par_fmt(p, after=5)
    _label(p, "Descripción del producto requerido", color=LABEL_BLUE)
    p2 = c.add_paragraph()
    _par_fmt(p2, line=1.35)
    _run(p2, text, size=10, color=BODY)


def _specs_table(doc, rows: List[tuple]):
    """Tabla de dos columnas de pares etiqueta/valor, como la del PDF."""
    n = (len(rows) + 1) // 2
    t = doc.add_table(rows=n, cols=4)
    _table_no_borders(t)
    half = CONTENT_W / 2
    lw = Emu(int(half * 0.46))
    vw = Emu(int(half - lw))
    _table_fixed(t, [lw, vw, lw, vw])
    for r in range(n):
        row = t.rows[r]
        _row_cant_split(row)
        for j in range(2):
            idx = r * 2 + j
            lc, vc = row.cells[j * 2], row.cells[j * 2 + 1]
            for cell in (lc, vc):
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            edge = (RULE, 6)
            soft = (RULE_SOFT, 6)
            top = edge if r == 0 else None
            bottom = edge if r == n - 1 else soft
            _cell_borders(lc, top=top, bottom=bottom, left=edge if j == 0 else soft)
            _cell_borders(vc, top=top, bottom=bottom, right=edge if j == 1 else None)
            _cell_margins(lc, top=6, bottom=7, left=11, right=3)
            _cell_margins(vc, top=6, bottom=7, left=3, right=11)
            if idx < len(rows):
                label, value = rows[idx]
                _cell_text(lc, label, size=9, color=MUTED)
                _cell_text(vc, value, size=9.75, color=INK, bold=True, align=WD_ALIGN_PARAGRAPH.RIGHT)


def _item(doc, schema, item: Dict[str, Any], num: str):
    atributos = item.get("atributos") or {}
    title = (item.get("nombre") or "").strip() or P.fallback_title(schema, atributos)
    qty = item.get("cantidad")
    try:
        qty = int(qty) if qty not in (None, "") and int(qty) > 0 else None
    except (TypeError, ValueError):
        qty = None

    # Como en el PDF (KeepTogether), cada compra no se parte entre páginas:
    # todo el bloque encadena "mantener con el siguiente" hasta su último
    # renglón (ver _keep_block al final).
    start = len(doc.element.body)
    _title_row(doc, num, title, qty)
    _par_fmt(doc.add_paragraph(), after=0, line=0.6)

    desc = (item.get("descripcion") or "").strip()
    if desc:
        _description_box(doc, desc)
        _par_fmt(doc.add_paragraph(), after=0, line=0.6)

    rows = [(attr.label, P.format_value(attr, v)) for attr, v in P._present_attrs(schema, atributos)]
    if rows:
        lp = _par_fmt(doc.add_paragraph(), before=2, after=5, keep_next=True)
        _label(lp, "Características técnicas requeridas")
        _specs_table(doc, rows)
    free = P._free_labels(schema, atributos)
    if free and rows:
        np_ = _par_fmt(doc.add_paragraph(), before=6, after=0, line=1.3)
        _run(np_, "Sin exigencia: ", size=9, color=INK, bold=True)
        _run(np_, P._join_es(free) + ".", size=9, color=MUTED)
    _keep_block(list(doc.element.body)[start:])


def _keep_block(elements):
    """Marca "mantener con el siguiente" en todos los párrafos del bloque
    salvo los del último elemento, y que ninguna fila de tabla se parta."""
    for k, el in enumerate(elements):
        if k == len(elements) - 1:
            break
        for p in el.iter(qn("w:p")):
            pPr = p.get_or_add_pPr()
            if pPr.find(qn("w:keepNext")) is None:
                pPr.insert(0, OxmlElement("w:keepNext"))


# ─── Documento ──────────────────────────────────────────────────────────────

def build_requirements_docx(
    schema,
    items: List[Dict[str, Any]],
    session_id: str = "",
    fecha: Optional[datetime.date] = None,
) -> bytes:
    """Mismos parámetros que pdf_service.build_requirements_pdf; devuelve los
    bytes del .docx."""
    fecha = fecha or datetime.date.today()
    referencia = "REQ-" + (session_id.replace("-", "")[:6].upper() or "000000")

    doc = Document()
    # Estilo base del documento
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.font.size = Pt(10)
    st.font.color.rgb = _rgb(BODY)
    st.paragraph_format.space_after = Pt(0)

    core = doc.core_properties
    core.title = "Especificaciones técnicas"
    core.author = "Asistente IA · Compras Públicas"
    core.subject = f"Requerimiento de compra {referencia}"

    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = MARGIN
    sec.top_margin = Cm(2.9)
    sec.bottom_margin = Cm(2.2)
    sec.header_distance = Cm(1.0)
    sec.footer_distance = Cm(0.9)
    sec.different_first_page_header_footer = True
    _first_header(sec)
    _later_header(sec, referencia)
    _footer(sec.first_page_footer)
    _footer(sec.footer)

    h1 = doc.paragraphs[0] if doc.paragraphs else doc.add_paragraph()
    _par_fmt(h1, before=10, after=12)
    _run(h1, "Especificaciones técnicas", size=19.5, color=NAVY, bold=True)

    _meta_strip(doc, P._fecha_es(fecha), referencia, schema.label, len(items))
    _par_fmt(doc.add_paragraph(), after=10)

    for i, item in enumerate(items):
        _item(doc, schema, item, f"{i + 1:02d}")
        if i < len(items) - 1:
            _par_fmt(doc.add_paragraph(), after=14)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
