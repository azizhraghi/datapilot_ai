"""Printable DataPilot report, with pagination and evaluation metrics."""
import re

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def clean_text(value):
    value = re.sub(r'\*\*|`', '', str(value))
    value = value.translate(str.maketrans({'–': '-', '—': '-', '‑': '-', '“': '"', '”': '"', '’': "'", '…': '...'}))
    return value.encode('latin-1', errors='replace').decode('latin-1')


class ReportPDF(FPDF):
    def header(self):
        self.set_fill_color(20, 54, 46)
        self.rect(0, 0, 210, 28, 'F')
        self.set_xy(15, 8)
        self.set_text_color(255, 255, 255)
        self.set_font('Helvetica', 'B', 19)
        self.cell(0, 9, 'DataPilot AI')
        self.set_xy(15, 18)
        self.set_font('Helvetica', '', 9)
        self.cell(0, 5, 'DATA INTELLIGENCE WORKSPACE  /  ANALYSIS REPORT')
        self.set_y(36)
        self.set_text_color(35, 59, 49)

    def footer(self):
        self.set_y(-15)
        self.set_draw_color(216, 230, 220)
        self.line(15, self.get_y(), 195, self.get_y())
        self.set_font('Helvetica', '', 9)
        self.set_text_color(100, 128, 112)
        self.cell(90, 10, 'DataPilot AI  |  Generated from computed evidence')
        self.cell(90, 10, f'Page {self.page_no()}', align='R')


def generate_pdf(state):
    pdf = ReportPDF(format='A4')
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(True, margin=21)
    pdf.add_page()
    profile = state['profile']
    pdf.set_font('Helvetica', 'B', 24)
    pdf.multi_cell(0, 12, 'Dataset analysis', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font('Helvetica', '', 10)
    pdf.multi_cell(0, 6, clean_text(state.get('name', 'Dataset')), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)
    start_y = pdf.get_y()
    figures = [('Records', f"{profile['rows']:,}"), ('Columns', str(profile['columns'])), ('Missing cells', str(sum(profile['missing'].values()))), ('Duplicates', str(profile['duplicates']))]
    for index, (label, value) in enumerate(figures):
        x = 15 + index * 45.5
        pdf.set_fill_color(232, 244, 235)
        pdf.rect(x, start_y, 43, 24, 'F')
        pdf.set_xy(x + 3, start_y + 3)
        pdf.set_font('Helvetica', '', 9)
        pdf.cell(37, 5, label)
        pdf.set_xy(x + 3, start_y + 10)
        pdf.set_font('Helvetica', 'B', 18)
        pdf.cell(37, 9, value)
    pdf.set_y(start_y + 31)
    for line in state['report'].splitlines():
        if not line.strip() or line.startswith('# '):
            continue
        if line.startswith('## '):
            pdf.ln(3)
            pdf.set_font('Helvetica', 'B', 14)
            pdf.set_text_color(22, 108, 84)
            pdf.multi_cell(0, 8, clean_text(line.lstrip('# ')), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_text_color(35, 59, 49)
        else:
            pdf.set_font('Helvetica', '', 10)
            pdf.multi_cell(0, 5.5, clean_text(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(1)
    ml = state['ml']
    if ml['status'] == 'Completed':
        if pdf.get_y() > 225:
            pdf.add_page()
        pdf.ln(5)
        pdf.set_font('Helvetica', 'B', 13)
        pdf.set_text_color(22, 108, 84)
        pdf.cell(0, 8, 'Cross-validation model comparison', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        widths = (79, 51, 50)
        metrics = ('F1', 'CV deviation') if ml['task'] == 'Classification' else ('R2', 'CV deviation')
        pdf.set_fill_color(20, 54, 46)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font('Helvetica', 'B', 10)
        for width, label in zip(widths, ('Model', *metrics)):
            pdf.cell(width, 8, label, fill=True)
        pdf.ln()
        pdf.set_text_color(35, 59, 49)
        for index, row in enumerate(ml['models']):
            pdf.set_fill_color(239, 247, 240) if index % 2 == 0 else pdf.set_fill_color(255, 255, 255)
            pdf.set_font('Helvetica', '', 10)
            for width, value in zip(widths, (row['model'], f"{row[ml['selection_metric']]:.4f}", f"{row['cv_std']:.4f}")):
                pdf.cell(width, 8, clean_text(value), fill=True)
            pdf.ln()
    return bytes(pdf.output())
