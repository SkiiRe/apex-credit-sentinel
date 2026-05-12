"""Build the 1-page Data Dictionary PDF (Deliverable #1)."""

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, PageBreak)
from reportlab.lib.enums import TA_LEFT, TA_CENTER

OUT = '/home/claude/hackathon/Data_Dictionary.pdf'

doc = SimpleDocTemplate(OUT, pagesize=letter,
                        leftMargin=0.45*inch, rightMargin=0.45*inch,
                        topMargin=0.4*inch, bottomMargin=0.4*inch)

styles = getSampleStyleSheet()
title_style = ParagraphStyle('Title', parent=styles['Heading1'],
                              fontSize=15, textColor=colors.HexColor('#0A2540'),
                              alignment=TA_CENTER, spaceAfter=2)
sub_style = ParagraphStyle('Sub', parent=styles['Normal'],
                            fontSize=9, textColor=colors.HexColor('#5A6F87'),
                            alignment=TA_CENTER, spaceAfter=10)
section_style = ParagraphStyle('Section', parent=styles['Heading2'],
                                fontSize=11, textColor=colors.HexColor('#1E4D7B'),
                                spaceBefore=8, spaceAfter=4)
body_style = ParagraphStyle('Body', parent=styles['Normal'], fontSize=8.5,
                             leading=11)

story = []

story.append(Paragraph("APEX GLOBAL BANK — Data Dictionary", title_style))
story.append(Paragraph(
    "Emerging Market Entrepreneurs Loan Product · "
    "1,000 synthetic borrowers · 20 features + 1 target",
    sub_style
))

# ── Why behavioral data ──
story.append(Paragraph("Why this feature mix?", section_style))
story.append(Paragraph(
    "Emerging-market entrepreneurs typically have <b>thin traditional credit files</b>. "
    "Standard models that lean on credit score, income, and collateral systematically "
    "decline creditworthy borrowers from this segment. We deliberately balanced "
    "<b>10 traditional</b> and <b>10 behavioral</b> features so the model can detect "
    "creditworthiness through patterns of <i>behavior</i> — bank loyalty, utility-bill "
    "punctuality, app engagement, balance stability, and network quality — which legacy "
    "scorecards ignore.",
    body_style
))

def make_table(title, rows):
    """rows: list of (variable, type, description+rationale)."""
    story.append(Paragraph(title, section_style))
    table_data = [['Variable', 'Type', 'Description & rationale']]
    for r in rows:
        table_data.append([
            Paragraph(f"<b>{r[0]}</b>", body_style),
            Paragraph(r[1], body_style),
            Paragraph(r[2], body_style),
        ])
    t = Table(table_data, colWidths=[1.55*inch, 0.75*inch, 5.3*inch], repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0A2540')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 8.5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1),
            [colors.HexColor('#F5F7FA'), colors.white]),
        ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#CCCCCC')),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('LEFTPADDING', (0,0), (-1,-1), 4),
        ('RIGHTPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t)

traditional = [
    ('age', 'int', "Borrower age (21–65). Proxy for life-stage financial stability."),
    ('monthly_income_usd', 'float', "Self-reported monthly income. Lognormal distribution mirrors real income spread in emerging markets."),
    ('employment_years', 'float', "Tenure at current employer. Longer tenure → cash-flow predictability."),
    ('existing_debts_usd', 'float', "Sum of outstanding debts. Used with income to compute debt-to-income burden."),
    ('loan_amount_usd', 'float', "Requested principal ($500–$25,000). Higher principal → larger exposure if default."),
    ('loan_term_months', 'int', "Repayment horizon (6–48 months). Longer terms = more uncertainty."),
    ('credit_score', 'int', "Bureau score (300–850). Industry standard; weak alone for this segment but useful when combined."),
    ('num_dependents', 'int', "Household dependents. Higher count strains disposable income."),
    ('education_level', 'cat', "{HighSchool, Diploma, Bachelor, Master}. Loosely correlates with income stability."),
    ('has_collateral', 'binary', "1 if borrower offers collateral. Strong mitigator that recovers principal on default."),
]
make_table("Traditional features (10)", traditional)

behavioral = [
    ('app_session_minutes_monthly', 'float', "Minutes spent in the banking app per month. Proxy for financial engagement and attention."),
    ('utility_payment_latency_days', 'float', "Average days late on utility bills. Direct behavioral signal of payment discipline."),
    ('mobile_money_txns_monthly', 'int', "Mobile-money transaction count. Indicator of digital-economy participation and cash velocity."),
    ('social_sentiment_score', 'float', "0–1 NLP score from anonymized social/community signals. Higher = stable reputation."),
    ('overdraft_freq_6m', 'int', "Overdrafts in past 6 months. The single strongest behavioral red flag for default."),
    ('avg_balance_volatility', 'float', "Coefficient of variation of monthly balance. High volatility = cash-flow stress."),
    ('gps_workplace_consistency', 'float', "0–1 score for GPS pings at the declared workplace. Verifies employment stability."),
    ('loyalty_years_with_bank', 'float', "Years as an Apex customer. The classic 'mitigating factor' for borderline cases."),
    ('network_credit_score_avg', 'int', "Avg credit score of borrower's transaction-network contacts (anonymized). Peer-effect signal."),
    ('ecommerce_purchase_diversity', 'int', "Distinct e-commerce categories purchased. Diversified spending = broader economic engagement."),
]
make_table("Behavioral features (10)", behavioral)

# ── Target + ethical notes ──
story.append(Paragraph("Target variable & ethical notes", section_style))
story.append(Paragraph(
    "<b>loan_status</b> (binary): <b>0</b> = Default, <b>1</b> = Paid. "
    "Base default rate ≈ <b>29.5%</b> — calibrated to published emerging-market SME benchmarks. "
    "Defaults are generated from a latent multi-factor risk score with realistic noise, "
    "so no single variable is deterministic. <b>Bias guardrails</b>: we exclude all "
    "protected attributes (gender, ethnicity, religion). The agent always surfaces "
    "mitigating factors and routes Grey-Zone cases to a human loan officer — "
    "humans hold the final decision.",
    body_style
))

doc.build(story)
print(f"✓ Built {OUT}")
