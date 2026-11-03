"""Generate the four sample enterprise PDFs used by the demo and the evaluation set.

  python scripts/make_sample_pdfs.py            # writes data/samples/*.pdf

The company "Northwind Analytics" is fictional. The documents deliberately contain:
tables with units, charts as images, a vector flowchart, formulas, a scanned (image-only) memo,
and two conflicts between documents (meal allowance, receipt threshold).
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Flowable, Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "samples"
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=20, spaceAfter=10)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=14, spaceBefore=10, spaceAfter=6)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=10.5, leading=15, spaceAfter=6)
CAP = ParagraphStyle("CAP", parent=ss["BodyText"], fontSize=9.5, textColor=colors.HexColor("#333333"),
                     spaceBefore=4, spaceAfter=8)
F = ParagraphStyle("F", parent=P, fontName="Courier", fontSize=10.5, leftIndent=20, spaceBefore=4, spaceAfter=8)


HDR = ParagraphStyle("HDR", parent=ss["BodyText"], fontName="Helvetica-Bold", fontSize=9.5, leading=11)


def hdr(text):
    return Paragraph(text, HDR)


def table(rows, widths=None):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#555555")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7f3")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def bar_chart(labels, values, title, ylabel, color):
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    bars = ax.bar(labels, values, color=color)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v}", ha="center", va="bottom", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(values) * 1.18)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=15 * cm, height=8 * cm)


class Flowchart(Flowable):
    """A vector flowchart drawn with lines and boxes (no image), like diagrams exported from Visio."""

    def __init__(self, steps, width=16 * cm, height=5.2 * cm):
        super().__init__()
        self.steps, self.width, self.height = steps, width, height

    def draw(self):
        c = self.canv
        n = len(self.steps)
        cols = 3
        bw, bh, gapx, gapy = 4.4 * cm, 1.4 * cm, 1.2 * cm, 1.2 * cm
        pos = []
        for i, _ in enumerate(self.steps):
            row, col = divmod(i, cols)
            col = col if row % 2 == 0 else cols - 1 - col
            pos.append((col * (bw + gapx), self.height - bh - row * (bh + gapy) - 0.2 * cm))
        c.setStrokeColor(colors.HexColor("#1f4e8c"))
        c.setLineWidth(1.2)
        for i, ((x, y), label) in enumerate(zip(pos, self.steps)):
            c.setFillColor(colors.HexColor("#eef3fb"))
            c.roundRect(x, y, bw, bh, 6, stroke=1, fill=1)
            c.setFillColor(colors.black)
            c.setFont("Helvetica", 9)
            c.drawCentredString(x + bw / 2, y + bh / 2 - 3, f"{i + 1}. {label}")
            if i < n - 1:
                nx, ny = pos[i + 1]
                if abs(ny - y) < 1:
                    x0 = x + bw if nx > x else x
                    x1 = nx if nx > x else nx + bw
                    c.line(x0, y + bh / 2, x1, y + bh / 2)
                else:
                    c.line(x + bw / 2, y, nx + bw / 2, ny + bh)


def build(name, story):
    OUT.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT / name), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title=name.replace("_", " ")[:-4],
                            author="Northwind Analytics (fictional)")
    doc.build(story)
    print("wrote", OUT / name)


def employee_handbook():
    s = [Paragraph("Northwind Analytics Employee Handbook", H1),
         Paragraph("Version 3.2, issued January 2022. Applies to all permanent employees.", P),
         Paragraph("1. Introduction", H2),
         Paragraph("This handbook describes the policies that govern employment at Northwind Analytics. "
                   "Where a dedicated policy exists (for example the Travel and Expense Policy), employees should "
                   "also consult that document. Questions about this handbook should be sent to the People Team.", P),
         Paragraph("2. Working Hours", H2),
         Paragraph("The standard working week is 40 hours, Monday to Friday. Normal office hours are 09:00 to 18:00 "
                   "with a one-hour lunch break. All employees must be available during core hours, 11:00 to 16:00, "
                   "regardless of where they work.", P),
         Paragraph("Overtime must be approved in advance by the line manager. Approved overtime is compensated "
                   "with time off in lieu at a rate of 1.5 hours for every hour worked.", P),
         PageBreak(),
         Paragraph("3. Leave Policy", H2),
         Paragraph("Every permanent employee receives 24 days of paid annual leave per calendar year. Annual leave "
                   "accrues at 2 days per completed month of service. A maximum of 5 unused annual leave days may be "
                   "carried forward into the next calendar year; any remaining balance lapses on 31 March.", P),
         Paragraph("Employees are entitled to 12 days of paid sick leave per year. A medical certificate is required "
                   "for any sick leave longer than 2 consecutive days.", P),
         Paragraph("Parental leave: birth mothers receive 26 weeks of paid maternity leave. Fathers and partners "
                   "receive 4 weeks of paid paternity leave, which must be taken within 6 months of the birth or "
                   "adoption.", P),
         PageBreak(),
         Paragraph("4. Probation and Notice Periods", H2),
         Paragraph("Probation and notice periods depend on the employee's grade, as shown in Table 1. During "
                   "probation, either party may end employment with 15 days' notice.", P),
         Paragraph("Table 1: Probation and notice period by grade", CAP),
         table([["Grade", "Title", "Probation (months)", "Notice period (days)"],
                ["G1", "Associate", "6", "30"],
                ["G2", "Senior Associate", "6", "45"],
                ["M1", "Manager", "3", "60"],
                ["M2", "Senior Manager", "3", "90"],
                ["D1", "Director", "3", "90"]], [2 * cm, 4.5 * cm, 4 * cm, 4.5 * cm]),
         Spacer(1, 10),
         Paragraph("Notice periods may be shortened only with the written agreement of the department head.", P),
         PageBreak(),
         Paragraph("5. Remote Work", H2),
         Paragraph("After completing probation, employees may work remotely for up to 2 days per week with their "
                   "manager's approval. Remote workers receive an internet allowance of $30 per month.", P),
         Paragraph("6. Business Travel", H2),
         Paragraph("Business travel must be approved in advance by the line manager. Employees travelling on approved "
                   "business may claim a meal allowance of $50 per day. Flights longer than 6 hours may be booked in "
                   "premium economy.", P),
         Paragraph("Receipts are required for all business expenses above $20.", P),
         PageBreak(),
         Paragraph("7. Performance Reviews and Bonus", H2),
         Paragraph("Performance reviews take place twice a year, in June and December. Each employee receives a rating "
                   "from 1 (unsatisfactory) to 5 (exceptional). The annual bonus is calculated as follows:", P),
         Paragraph("Bonus = Base Salary × Target Bonus % × Performance Multiplier", F),
         Paragraph("Table 2: Performance multiplier by rating", CAP),
         table([["Rating", "Description", "Performance multiplier"],
                ["5", "Exceptional", "1.5"], ["4", "Exceeds expectations", "1.2"], ["3", "Meets expectations", "1.0"],
                ["2", "Partially meets", "0.5"], ["1", "Unsatisfactory", "0"]], [2.5 * cm, 6 * cm, 5 * cm]),
         Spacer(1, 10),
         Paragraph("The target bonus is 10% of base salary for grades G1 and G2, and 15% for grades M1 and above.", P)]
    build("employee_handbook.pdf", s)


def expense_policy():
    s = [Paragraph("Travel and Expense Policy 2024", H1),
         Paragraph("Effective 1 April 2024. This policy supersedes all earlier travel and expense guidance, "
                   "including Section 6 of the Employee Handbook.", P),
         Paragraph("1. General Rules", H2),
         Paragraph("Expenses must be reasonable, necessary and directly related to company business. Itemised receipts "
                   "are required for any expense above $25. Claims must be submitted within 30 days of the date the "
                   "expense was incurred; late claims require approval from the Finance Director.", P),
         Paragraph("Alcohol, personal entertainment, traffic fines and upgrades for personal convenience are never "
                   "reimbursable.", P),
         PageBreak(),
         Paragraph("2. Accommodation and Daily Allowances", H2),
         Paragraph("Hotel costs are reimbursed up to the nightly cap for the destination's city tier (Table 1). "
                   "Meal allowance: employees on approved business travel may claim a meal allowance of $60 per day, "
                   "regardless of city tier.", P),
         Paragraph("Table 1: Per diem limits by city tier (USD)", CAP),
         table([[hdr(t) for t in ("City tier", "Example cities", "Hotel cap (USD/night)", "Local transport (USD/day)", "Incidentals (USD/day)")],
                ["Tier 1", "New York, London, Singapore", "250", "40", "15"],
                ["Tier 2", "Austin, Manchester, Pune", "180", "30", "10"],
                ["Tier 3", "All other locations", "120", "20", "10"]],
               [2 * cm, 5.2 * cm, 3.2 * cm, 3.2 * cm, 3 * cm]),
         Spacer(1, 10),
         Paragraph("Stays longer than 14 consecutive nights must use serviced apartments where available.", P),
         PageBreak(),
         Paragraph("3. Mileage", H2),
         Paragraph("Employees who use a personal car for business travel are reimbursed per kilometre driven, plus any "
                   "road tolls paid. The mileage rate is $0.45 per km.", P),
         Paragraph("Mileage reimbursement = Distance (km) × Rate per km + Tolls", F),
         Paragraph("4. Approval Limits", H2),
         Paragraph("Every expense claim must be approved according to the approval matrix in Table 2.", P),
         Paragraph("Table 2: Expense approval matrix", CAP),
         table([["Claim amount (USD)", "Required approver"],
                ["Up to 500", "Line manager"],
                ["501 to 5,000", "Department head"],
                ["5,001 to 25,000", "Finance Director"],
                ["Above 25,000", "CFO and CEO"]], [6 * cm, 7 * cm]),
         PageBreak(),
         Paragraph("5. Travel Spend Overview", H2),
         Paragraph("Figure 1 shows how company travel spend was distributed across categories in FY2024. Airfare "
                   "remains the largest category, which is why advance booking is required for all flights.", P),
         bar_chart(["Airfare", "Hotels", "Meals", "Ground", "Other"], [420, 310, 145, 85, 40],
                   "Travel expense by category, FY2024", "USD thousands", "#3b6fb6"),
         Paragraph("Figure 1: Travel expense by category, FY2024 (USD thousands)", CAP),
         Paragraph("Flights must be booked at least 14 days before departure unless the travel is urgent.", P)]
    build("expense_policy_2024.pdf", s)


def financial_procedures():
    s = [Paragraph("Financial Procedures Manual", H1),
         Paragraph("Finance Department, FY2024 edition.", P),
         Paragraph("1. Budget Cycle", H2),
         Paragraph("The annual budget is prepared by department heads in December and approved by the Board in "
                   "February. Forecasts are updated every quarter. The fiscal year runs from January to December.", P),
         Paragraph("Department heads are accountable for spending within their approved budget. Reallocations "
                   "between cost centres above $50,000 require CFO approval.", P),
         PageBreak(),
         Paragraph("2. Revenue Reporting", H2),
         Paragraph("Revenue is recognised when the service is delivered. Quarterly revenue for the last two fiscal "
                   "years is shown in Table 1.", P),
         Paragraph("Table 1: Quarterly revenue (USD millions)", CAP),
         table([["Quarter", "FY2023", "FY2024"],
                ["Q1", "12.4", "14.1"], ["Q2", "13.0", "15.3"], ["Q3", "13.8", "16.0"], ["Q4", "15.2", "17.6"]],
               [4 * cm, 4 * cm, 4 * cm]),
         Spacer(1, 10),
         Paragraph("Operating expenses for FY2024 were USD 48.5 million.", P),
         PageBreak(),
         Paragraph("3. Budget Variance", H2),
         Paragraph("Each department reports its budget variance monthly. Variance is calculated as:", P),
         Paragraph("Budget variance (%) = (Actual − Budget) / Budget × 100", F),
         Paragraph("Variances above 10% must be explained in the monthly review meeting.", P),
         Paragraph("4. Headcount", H2),
         bar_chart(["Engineering", "Sales", "Operations", "Finance", "HR"], [220, 140, 95, 35, 25],
                   "Headcount by department, end of FY2024", "Employees", "#2e8b57"),
         Paragraph("Figure 2: Headcount by department at the end of FY2024", CAP),
         PageBreak(),
         Paragraph("5. Procurement", H2),
         Paragraph("All purchases follow the approval workflow in Figure 3. Three written quotations are required for "
                   "purchases above $10,000. Standard supplier payment terms are net 45 days.", P),
         Flowchart(["Purchase request", "Manager approval", "Procurement review",
                    "Purchase order issued", "Goods received", "Invoice paid"]),
         Paragraph("Figure 3: Purchase approval workflow", CAP),
         Paragraph("Purchases without a purchase order will not be paid.", P)]
    build("financial_procedures.pdf", s)


def scanned_memo():
    """Render a memo, rasterise it, and save it as an image-only PDF (like a scan)."""
    tmp = io.BytesIO()
    doc = SimpleDocTemplate(tmp, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2.5 * cm)
    big = ParagraphStyle("big", parent=P, fontSize=12, leading=18)
    doc.build([
        Paragraph("MEMO: IT Security and Records Retention", H1),
        Paragraph("From: IT Department. To: All staff. Date: 3 June 2024.", big),
        Paragraph("Passwords must be changed every 90 days and must contain at least 12 characters.", big),
        Paragraph("Multi-factor authentication is mandatory for all remote access to company systems.", big),
        Paragraph("All company laptops must use full-disk encryption. Lost or stolen devices must be reported to the "
                  "IT helpdesk within 24 hours by calling extension 4400.", big),
        PageBreak(),
        Paragraph("Records Retention", H2),
        Paragraph("Financial records must be retained for 7 years. Employee personnel files are kept for 6 years "
                  "after the employee leaves. Email is retained for 3 years and then deleted automatically.", big),
        Paragraph("Questions about this memo should be sent to the IT helpdesk.", big)])
    src = fitz.open(stream=tmp.getvalue(), filetype="pdf")
    out = fitz.open()
    for page in src:
        pix = page.get_pixmap(dpi=150, colorspace=fitz.csGRAY)
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=pix.tobytes("png"))
    OUT.mkdir(parents=True, exist_ok=True)
    out.save(OUT / "it_security_memo_scanned.pdf")
    print("wrote", OUT / "it_security_memo_scanned.pdf")


if __name__ == "__main__":
    employee_handbook()
    expense_policy()
    financial_procedures()
    scanned_memo()
