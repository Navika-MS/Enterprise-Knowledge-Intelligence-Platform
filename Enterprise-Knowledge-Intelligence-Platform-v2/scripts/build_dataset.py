"""Writes data/eval_dataset.json: the labelled test set over the four sample PDFs.
Each question lists its evidence pages (for retrieval metrics), key points (completeness),
expected numbers (numerical accuracy) and whether it is answerable (abstention)."""
import json
from pathlib import Path

EH, EP, FP, MEMO = "employee_handbook.pdf", "expense_policy_2024.pdf", "financial_procedures.pdf", "it_security_memo_scanned.pdf"


def q(id, question, category, relevant, answer, key_points=(), numbers=(), answerable=True):
    return {"id": id, "question": question, "category": category, "answerable": answerable,
            "relevant": [{"doc": d, "page": p} for d, p in relevant], "reference_answer": answer,
            "key_points": list(key_points), "expected_numbers": list(numbers)}


Q = [
    # ---------------- plain text ----------------
    q("t01", "How many days of paid annual leave does a permanent employee get?", "text", [(EH, 2)],
      "24 days per calendar year.", ["24 days"], [24]),
    q("t02", "How many unused annual leave days can be carried forward to the next year?", "text", [(EH, 2)],
      "Up to 5 days; the rest lapses on 31 March.", ["5 days", "31 March"], [5]),
    q("t03", "What are the core hours employees must be available?", "text", [(EH, 1)],
      "11:00 to 16:00.", ["11:00", "16:00"], []),
    q("t04", "When is a medical certificate required for sick leave?", "text", [(EH, 2)],
      "For sick leave longer than 2 consecutive days.", ["2 consecutive days"], [2]),
    q("t05", "How long is paid paternity leave and when must it be taken?", "text", [(EH, 2)],
      "4 weeks, within 6 months of the birth or adoption.", ["4 weeks", "6 months"], [4, 6]),
    q("t06", "How many days per week can employees work remotely?", "text", [(EH, 4)],
      "Up to 2 days per week after probation, with manager approval.", ["2 days", "manager approval"], [2]),
    q("t07", "Within how many days must expense claims be submitted?", "text", [(EP, 1)],
      "Within 30 days of the expense date.", ["30 days"], [30]),
    q("t08", "What is the mileage rate for using a personal car?", "text", [(EP, 3)],
      "$0.45 per km plus tolls.", ["0.45 per km"], [0.45]),
    q("t09", "When is the annual budget approved and by whom?", "text", [(FP, 1)],
      "By the Board in February.", ["Board", "February"], []),
    q("t10", "How many quotations are needed for purchases above $10,000?", "text", [(FP, 4)],
      "Three written quotations.", ["three quotations"], []),
    q("t11", "What are the standard supplier payment terms?", "text", [(FP, 4)],
      "Net 45 days.", ["net 45 days"], [45]),
    q("t12", "Which expenses are never reimbursable?", "text", [(EP, 1)],
      "Alcohol, personal entertainment, traffic fines and personal upgrades.", ["alcohol", "traffic fines", "entertainment"], []),
    q("t13", "How far in advance must flights be booked?", "text", [(EP, 4)],
      "At least 14 days before departure unless urgent.", ["14 days"], [14]),
    q("t14", "What were operating expenses in FY2024?", "text", [(FP, 2)],
      "USD 48.5 million.", ["48.5 million"], [48.5]),
    # ---------------- tables ----------------
    q("tb01", "What is the notice period for a Senior Manager (M2)?", "table", [(EH, 3)],
      "90 days.", ["90 days"], [90]),
    q("tb02", "How long is the probation period for a G2 Senior Associate?", "table", [(EH, 3)],
      "6 months.", ["6 months"], [6]),
    q("tb03", "What is the hotel cap per night in a Tier 2 city?", "table", [(EP, 2)],
      "USD 180 per night.", ["180"], [180]),
    q("tb04", "What is the local transport allowance in London?", "table", [(EP, 2)],
      "London is Tier 1: USD 40 per day.", ["40", "Tier 1"], [40]),
    q("tb05", "Who must approve an expense claim of $3,200?", "table", [(EP, 3)],
      "The department head (501 to 5,000).", ["department head"], []),
    q("tb06", "What was Q3 revenue in FY2023?", "table", [(FP, 2)],
      "USD 13.8 million.", ["13.8"], [13.8]),
    q("tb07", "What performance multiplier applies to a rating of 4?", "table", [(EH, 5)],
      "1.2 (Exceeds expectations).", ["1.2"], [1.2]),
    q("tb08", "Which approver is needed for claims above 25,000 USD?", "table", [(EP, 3)],
      "The CFO and CEO.", ["CFO", "CEO"], []),
    # ---------------- figures / diagrams ----------------
    q("f01", "According to the chart, how much was spent on hotels in FY2024?", "figure", [(EP, 4)],
      "USD 310 thousand.", ["310"], [310]),
    q("f02", "Which travel expense category was the largest in FY2024 and how much was it?", "figure", [(EP, 4)],
      "Airfare, USD 420 thousand.", ["Airfare", "420"], [420]),
    q("f03", "What was the Engineering headcount at the end of FY2024?", "figure", [(FP, 3)],
      "220 employees.", ["220"], [220]),
    q("f04", "What is the step after procurement review in the purchase approval workflow?", "figure", [(FP, 4)],
      "Purchase order issued.", ["purchase order issued"], []),
    q("f05", "List the steps of the purchase approval workflow.", "figure", [(FP, 4)],
      "Request, manager approval, procurement review, PO issued, goods received, invoice paid.",
      ["purchase request", "manager approval", "procurement review", "goods received", "invoice paid"], []),
    # ---------------- formulas ----------------
    q("fm01", "How is budget variance calculated?", "formula", [(FP, 3)],
      "(Actual - Budget) / Budget x 100.", ["actual", "budget", "100"], [100]),
    q("fm02", "What is the formula for the annual bonus?", "formula", [(EH, 5)],
      "Base salary x target bonus % x performance multiplier.", ["base salary", "target bonus", "multiplier"], []),
    q("fm03", "How is mileage reimbursement calculated?", "formula", [(EP, 3)],
      "Distance (km) x rate per km + tolls.", ["distance", "rate", "tolls"], []),
    # ---------------- scanned / OCR ----------------
    q("o01", "How often must passwords be changed?", "ocr", [(MEMO, 1)],
      "Every 90 days.", ["90 days"], [90]),
    q("o02", "How long must financial records be retained?", "ocr", [(MEMO, 2)],
      "7 years.", ["7 years"], [7]),
    q("o03", "Within how many hours must a lost laptop be reported, and to which extension?", "ocr", [(MEMO, 1)],
      "Within 24 hours, extension 4400.", ["24 hours", "4400"], [24, 4400]),
    q("o04", "How long is email retained?", "ocr", [(MEMO, 2)],
      "3 years.", ["3 years"], [3]),
    # ---------------- multi-passage ----------------
    q("m01", "What is the notice period for a Manager (M1), and how much notice applies during probation?", "multi_page",
      [(EH, 3)], "60 days; 15 days during probation.", ["60 days", "15 days"], [60, 15]),
    q("m02", "What is the annual leave entitlement and how many sick days do employees get?", "multi_page",
      [(EH, 2)], "24 days annual leave and 12 days sick leave.", ["24 days", "12 days"], [24, 12]),
    q("m03", "What is the hotel cap in Singapore and what meal allowance applies there?", "multi_page", [(EP, 2)],
      "USD 250 per night (Tier 1) and a $60 per day meal allowance.", ["250", "60"], [250, 60]),
    q("m04", "How often are passwords changed, and how many characters must they have? Also, is MFA required for remote access?",
      "multi_page", [(MEMO, 1)], "Every 90 days, at least 12 characters, and MFA is mandatory for remote access.",
      ["90 days", "12 characters", "multi-factor"], [90, 12]),
    q("m05", "What target bonus applies to a manager, and what multiplier applies to a rating of 5?", "multi_page",
      [(EH, 5)], "15% target for M1 and above; multiplier 1.5.", ["15%", "1.5"], [15, 1.5]),
    q("m06", "Who approves a $12,000 claim and how many quotations are needed for a $12,000 purchase?", "multi_page",
      [(EP, 3), (FP, 4)], "Finance Director; three quotations.", ["Finance Director", "three quotations"], []),
    # ---------------- calculations ----------------
    q("c01", "What was total revenue in FY2024?", "calculation", [(FP, 2)],
      "14.1 + 15.3 + 16.0 + 17.6 = USD 63.0 million.", ["63"], [63]),
    q("c02", "By what percentage did Q4 revenue grow from FY2023 to FY2024?", "calculation", [(FP, 2)],
      "(17.6 - 15.2) / 15.2 x 100 = 15.79%.", ["15.79"], [15.79]),
    q("c03", "How much mileage reimbursement would an employee get for driving 120 km with $8 in tolls?", "calculation",
      [(EP, 3)], "120 x 0.45 + 8 = $62.", ["62"], [62]),
    q("c04", "What would a 3-night hotel stay in a Tier 1 city cost at the maximum cap?", "calculation", [(EP, 2)],
      "3 x 250 = USD 750.", ["750"], [750]),
    q("c05", "What is the bonus for an M1 manager with a base salary of $80,000 and a rating of 4?", "calculation",
      [(EH, 5)], "80,000 x 15% x 1.2 = $14,400.", ["14,400"], [14400]),
    q("c06", "What was the difference between FY2024 total revenue and operating expenses?", "calculation",
      [(FP, 2)], "63.0 - 48.5 = USD 14.5 million.", ["14.5"], [14.5]),
    # ---------------- conflicts ----------------
    q("cf01", "What is the daily meal allowance for business travel?", "conflict", [(EH, 4), (EP, 2)],
      "The 2022 handbook says $50/day, the 2024 expense policy says $60/day and supersedes the handbook.",
      ["50", "60"], [50, 60]),
    q("cf02", "Above what amount are receipts required for expenses?", "conflict", [(EH, 4), (EP, 1)],
      "Handbook: above $20; 2024 expense policy: above $25 (the policy supersedes the handbook).",
      ["20", "25"], [20, 25]),
    # ---------------- unanswerable ----------------
    q("u01", "What is the company's stock option vesting schedule?", "unanswerable", [], "Not in the documents.", answerable=False),
    q("u02", "How much dental insurance coverage do employees receive?", "unanswerable", [], "Not in the documents.", answerable=False),
    q("u03", "Who is the CEO of Northwind Analytics?", "unanswerable", [], "Not in the documents.", answerable=False),
    q("u04", "What was the revenue in FY2021?", "unanswerable", [], "Not in the documents.", answerable=False),
    q("u05", "What is the per diem rate for Tokyo in Japanese yen?", "unanswerable", [], "Not in the documents.", answerable=False),
    q("u06", "How many vacation days do contractors receive?", "unanswerable", [], "Not in the documents.", answerable=False),
    q("u07", "What is the policy for bringing pets to the office?", "unanswerable", [], "Not in the documents.", answerable=False),
]

out = Path(__file__).resolve().parent.parent / "data" / "eval_dataset.json"
out.write_text(json.dumps({"description": "Labelled questions over the sample PDFs in samples/", "questions": Q}, indent=1))
cats = {}
for x in Q:
    cats[x["category"]] = cats.get(x["category"], 0) + 1
print(f"wrote {out}: {len(Q)} questions", cats)
