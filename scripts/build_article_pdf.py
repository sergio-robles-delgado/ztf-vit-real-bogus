"""Renderiza el artículo editable en seis páginas, con ReportLab del runtime."""
import json
from html import escape
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'documentacion'


def formatted(value):
    value = escape(value)
    for exponent in ('4', '5', '6'):
        superscript = {'4': '⁴', '5': '⁵', '6': '⁶'}[exponent]
        value = value.replace('10⁻'+superscript, '10<super>-'+exponent+'</super>')
    return value.replace('QKᵀ', 'QK<super>T</super>').replace('–', '-').replace('−', '-')


def main():
    pdfmetrics.registerFont(TTFont('Article', 'C:/Windows/Fonts/arial.ttf'))
    pdfmetrics.registerFont(TTFont('ArticleBold', 'C:/Windows/Fonts/arialbd.ttf'))
    pdfmetrics.registerFontFamily('Article', normal='Article', bold='ArticleBold', italic='Article', boldItalic='ArticleBold')
    styles = {
        'title': ParagraphStyle('title', fontName='ArticleBold', fontSize=18, leading=22, textColor=colors.HexColor('#153a50'), spaceAfter=15),
        'section': ParagraphStyle('section', fontName='ArticleBold', fontSize=15, leading=19, textColor=colors.HexColor('#153a50'), spaceAfter=14),
        'h2': ParagraphStyle('h2', fontName='ArticleBold', fontSize=10.8, leading=14, spaceBefore=7, spaceAfter=5),
        'p': ParagraphStyle('p', fontName='Article', fontSize=10, leading=13.7, spaceAfter=8, alignment=TA_LEFT),
        'small': ParagraphStyle('small', fontName='Article', fontSize=8.2, leading=10.5, spaceAfter=4),
        'cell': ParagraphStyle('cell', fontName='Article', fontSize=9.3, leading=12),
        'headcell': ParagraphStyle('headcell', fontName='ArticleBold', fontSize=9.3, leading=12, textColor=colors.white),
    }
    destination = DOCS/'articulo.pdf'
    document = SimpleDocTemplate(str(destination), pagesize=A4, rightMargin=46, leftMargin=46,
                                 topMargin=45, bottomMargin=42,
                                 title='ViT para clasificación de candidatos ZTF', author='Sergio Bernardo Robles Delgado')
    pages = json.loads((DOCS/'article_pages.json').read_text(encoding='utf-8'))
    flow = []
    for number, page in enumerate(pages):
        if number:
            flow.append(PageBreak())
        flow.append(Paragraph(escape(page['title']), styles['title' if number == 0 else 'section']))
        references = False
        for block in page['blocks']:
            kind = block['type']
            if kind == 'h2':
                references = block['text'] == 'Referencias'
                flow.append(Paragraph(escape(block['text']), styles['h2']))
            elif kind == 'p':
                flow.append(Paragraph(formatted(block['text']), styles['small' if references else 'p']))
            elif kind == 'table':
                values = block['values']
                cells = [[Paragraph(escape(value), styles['headcell' if i == 0 else 'cell']) for value in row]
                         for i, row in enumerate(values)]
                widths = ([195, 154, 154] if len(values[0]) == 3 else [185, 106, 106, 106])
                table = Table(cells, colWidths=widths, hAlign='LEFT')
                table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#153a50')),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f1f5f7'), colors.white]),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 6), ('TOPPADDING', (0, 0), (-1, -1), 6),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('LINEBELOW', (0, -1), (-1, -1), .5, colors.HexColor('#acbbc4'))]))
                flow.extend([table, Spacer(1, 10)])
            else:
                image = Image(str(DOCS/block['path']))
                scale = min(503/image.imageWidth, block['max_height']/image.imageHeight)
                image.drawWidth, image.drawHeight = image.imageWidth*scale, image.imageHeight*scale
                image.hAlign = 'CENTER'
                flow.append(KeepTogether([image, Spacer(1, 5), Paragraph(escape(block['caption']), styles['small']), Spacer(1, 7)]))
    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#d0dce3'))
        canvas.line(46, 31, A4[0]-46, 31)
        canvas.setFont('Article', 8)
        canvas.setFillColor(colors.HexColor('#526b79'))
        canvas.drawString(46, 20, 'S. B. Robles Delgado | ViT sobre ZTF-NEWg | Experimento inicial')
        canvas.drawRightString(A4[0]-46, 20, str(doc.page))
        canvas.restoreState()
    document.build(flow, onFirstPage=decorate, onLaterPages=decorate)
    from pypdf import PdfReader
    reader = PdfReader(destination)
    if len(reader.pages) != 6:
        raise ValueError(f'El artículo debe tener seis páginas; se generaron {len(reader.pages)}')
    print('Artículo PDF:', destination, '| páginas:', len(reader.pages))


if __name__ == '__main__':
    main()
