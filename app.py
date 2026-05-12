"""
APEX GLOBAL BANK — APEX CREDIT SENTINEL™
Agentic AI Credit Officer for Emerging Market Entrepreneurs

The Agent follows a 4-step protocol:
  1. INTAKE   — load borrower profile
  2. PREDICT  — query the winning ML model
  3. REASON   — if P(default) ∈ [40%, 60%] (Grey Zone), look for Mitigating Factors
  4. EXPLAIN  — produce a plain-language decision letter

Designed for human-in-the-loop oversight: the Loan Officer always has
final say. The Agent recommends, the human decides.
"""

import os
import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# Page config — set FIRST
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Apex Credit Sentinel™",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom styling — banker-grade UI
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #0A2540 0%, #1E4D7B 100%);
        padding: 1.5rem 2rem;
        border-radius: 8px;
        color: white;
        margin-bottom: 2rem;
    }
    .main-header h1 { color: white !important; margin: 0; font-size: 2rem; }
    .main-header p { color: #B8D4E8; margin: 0.3rem 0 0 0; }
    .decision-approve {
        background: #E8F5E9; border-left: 6px solid #2E7D32;
        padding: 1.2rem; border-radius: 6px; margin: 1rem 0;
    }
    .decision-deny {
        background: #FFEBEE; border-left: 6px solid #C62828;
        padding: 1.2rem; border-radius: 6px; margin: 1rem 0;
    }
    .decision-grey {
        background: #FFF8E1; border-left: 6px solid #F57F17;
        padding: 1.2rem; border-radius: 6px; margin: 1rem 0;
    }
    .metric-card {
        background: #F5F7FA; padding: 1rem; border-radius: 6px;
        border: 1px solid #E0E6ED;
    }
    .step-active { color: #1E4D7B; font-weight: 600; }
    .step-done { color: #2E7D32; }
    .step-pending { color: #999; }
    .protocol-box {
        background: #F8FAFC; border: 1px solid #E0E6ED;
        padding: 1rem; border-radius: 6px; font-family: 'Courier New', monospace;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load model + meta
# ─────────────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent

@st.cache_resource
def load_assets():
    """Load model + meta. If missing or sklearn version mismatch, retrain on the fly."""
    model_path = BASE / 'best_model.joblib'
    meta_path = BASE / 'model_meta.json'

    # If artifacts are missing OR unpickling fails (e.g. sklearn version drift
    # between training and the host), regenerate from scratch.
    need_train = not (model_path.exists() and meta_path.exists())
    if not need_train:
        try:
            model = joblib.load(model_path)
        except Exception:
            need_train = True

    if need_train:
        with st.spinner("First-time setup: training model (≈10s)..."):
            import subprocess, sys
            subprocess.run([sys.executable, str(BASE / '01_simulate_data.py')],
                           check=True, cwd=str(BASE))
            subprocess.run([sys.executable, str(BASE / '02_train_models.py')],
                           check=True, cwd=str(BASE))

    model = joblib.load(model_path)
    with open(meta_path) as f:
        meta = json.load(f)
    df = pd.read_csv(BASE / 'apex_borrowers.csv')
    return model, meta, df

model, meta, df_full = load_assets()

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class='main-header'>
  <h1>🏦 Apex Credit Sentinel™</h1>
  <p>Agentic AI Credit Officer · Emerging Market Entrepreneurs Loan Product</p>
  <p style='font-size:0.85rem;'>Model: <b>{meta['winning_model']}</b> · 
  AUC = {meta['metrics']['AUC_ROC']} · 
  Test FPR = {meta['metrics']['False_Positive_Rate']:.1%} · 
  Test Profit = ${meta['metrics']['Profitability_USD']:,.0f}</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — borrower intake form
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("### 📋 STEP 1 — INTAKE")
st.sidebar.caption("Load a sample profile or fill manually.")

# Preset borrowers from the test set — picked to demonstrate clear cases + grey zone
preset_choice = st.sidebar.selectbox(
    "Quick-load a borrower profile:",
    options=[
        "— Manual entry —",
        "🟢 Maria S. (strong applicant)",
        "🔴 Carlos M. (high-risk applicant)",
        "🟡 Amara O. (borderline — hidden strength)  ⭐ Pitch demo case",
    ]
)

# Hand-tuned profiles — Amara is the borderline case showcasing the Grey Zone
PROFILES = {
    "🟢 Maria S. (strong applicant)": dict(
        name="Maria Santos",
        age=38, monthly_income_usd=3200, employment_years=8.5,
        existing_debts_usd=800, loan_amount_usd=5000, loan_term_months=24,
        credit_score=735, num_dependents=1, education_level='Bachelor',
        has_collateral=1,
        app_session_minutes_monthly=85, utility_payment_latency_days=0.5,
        mobile_money_txns_monthly=42, social_sentiment_score=0.82,
        overdraft_freq_6m=0, avg_balance_volatility=0.15,
        gps_workplace_consistency=0.95, loyalty_years_with_bank=6.0,
        network_credit_score_avg=720, ecommerce_purchase_diversity=15,
    ),
    "🔴 Carlos M. (high-risk applicant)": dict(
        name="Carlos Mendez",
        age=26, monthly_income_usd=950, employment_years=0.5,
        existing_debts_usd=4200, loan_amount_usd=18000, loan_term_months=36,
        credit_score=480, num_dependents=3, education_level='HighSchool',
        has_collateral=0,
        app_session_minutes_monthly=12, utility_payment_latency_days=22,
        mobile_money_txns_monthly=5, social_sentiment_score=0.25,
        overdraft_freq_6m=6, avg_balance_volatility=1.4,
        gps_workplace_consistency=0.20, loyalty_years_with_bank=0.3,
        network_credit_score_avg=510, ecommerce_purchase_diversity=2,
    ),
    "🟡 Amara O. (borderline — hidden strength)  ⭐ Pitch demo case": dict(
        name="Amara Okonkwo",
        # On paper looks weak: low credit score, thin file, no collateral,
        # short employment, high existing debt, large loan request
        age=27, monthly_income_usd=1000, employment_years=0.8,
        existing_debts_usd=4000, loan_amount_usd=14000, loan_term_months=36,
        credit_score=505, num_dependents=3, education_level='HighSchool',
        has_collateral=0,
        # But behavioral signals are excellent: 6 years with us, perfectly
        # punctual on utilities, high engagement, healthy network. This
        # SHOULD land in the Grey Zone — exactly where human + AI cooperate.
        app_session_minutes_monthly=130, utility_payment_latency_days=0.3,
        mobile_money_txns_monthly=42, social_sentiment_score=0.68,
        overdraft_freq_6m=2, avg_balance_volatility=0.45,
        gps_workplace_consistency=0.88, loyalty_years_with_bank=6.0,
        network_credit_score_avg=590, ecommerce_purchase_diversity=12,
    ),
}

if preset_choice in PROFILES:
    p = PROFILES[preset_choice]
    name_default = p['name']
else:
    p = {}
    name_default = "Test Applicant"

with st.sidebar.form("intake_form"):
    name = st.text_input("Applicant Name", value=name_default)

    st.markdown("**Traditional indicators**")
    age = st.number_input("Age", 18, 75, value=p.get('age', 35))
    monthly_income_usd = st.number_input("Monthly income (USD)", 0.0, 20000.0,
                                          value=float(p.get('monthly_income_usd', 1500)))
    employment_years = st.number_input("Employment (years)", 0.0, 50.0,
                                        value=float(p.get('employment_years', 3.0)), step=0.5)
    existing_debts_usd = st.number_input("Existing debts (USD)", 0.0, 50000.0,
                                          value=float(p.get('existing_debts_usd', 1500)))
    loan_amount_usd = st.number_input("Loan amount requested (USD)", 500.0, 50000.0,
                                       value=float(p.get('loan_amount_usd', 5000)))
    _term_options = [6, 12, 18, 24, 36, 48]
    _term_default = p.get('loan_term_months', 24)
    _term_index = _term_options.index(_term_default) if _term_default in _term_options else 3
    loan_term_months = st.selectbox("Loan term (months)", _term_options, index=_term_index)
    credit_score = st.number_input("Credit score", 300, 850,
                                    value=int(p.get('credit_score', 640)))
    num_dependents = st.number_input("Number of dependents", 0, 10,
                                      value=int(p.get('num_dependents', 1)))
    education_level = st.selectbox("Education", meta['education_options'],
                                    index=meta['education_options'].index(
                                        p.get('education_level', 'Diploma')))
    has_collateral = st.selectbox("Has collateral", [0, 1],
                                   format_func=lambda x: "Yes" if x else "No",
                                   index=p.get('has_collateral', 0))

    st.markdown("**Behavioral indicators**")
    app_session_minutes_monthly = st.number_input("App session min/month", 0.0, 500.0,
                                                   value=float(p.get('app_session_minutes_monthly', 50)))
    utility_payment_latency_days = st.number_input("Utility bill payment latency (days)", 0.0, 60.0,
                                                    value=float(p.get('utility_payment_latency_days', 3)))
    mobile_money_txns_monthly = st.number_input("Mobile money txns/month", 0, 200,
                                                 value=int(p.get('mobile_money_txns_monthly', 20)))
    social_sentiment_score = st.slider("Social sentiment score (0-1)", 0.0, 1.0,
                                        value=float(p.get('social_sentiment_score', 0.55)), step=0.01)
    overdraft_freq_6m = st.number_input("Overdrafts (last 6 months)", 0, 30,
                                         value=int(p.get('overdraft_freq_6m', 1)))
    avg_balance_volatility = st.slider("Avg balance volatility (0-2)", 0.0, 2.0,
                                        value=float(p.get('avg_balance_volatility', 0.35)), step=0.01)
    gps_workplace_consistency = st.slider("GPS workplace consistency (0-1)", 0.0, 1.0,
                                           value=float(p.get('gps_workplace_consistency', 0.75)), step=0.01)
    loyalty_years_with_bank = st.number_input("Loyalty (years with bank)", 0.0, 50.0,
                                               value=float(p.get('loyalty_years_with_bank', 2.0)), step=0.5)
    network_credit_score_avg = st.number_input("Network credit score (avg of contacts)", 300, 850,
                                                value=int(p.get('network_credit_score_avg', 640)))
    ecommerce_purchase_diversity = st.number_input("E-commerce purchase diversity (categories)", 0, 50,
                                                    value=int(p.get('ecommerce_purchase_diversity', 8)))

    submitted = st.form_submit_button("🤖 Run Apex Sentinel Agent", use_container_width=True, type="primary")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def build_borrower_df(d: dict) -> pd.DataFrame:
    return pd.DataFrame([{k: d[k] for k in meta['features']}])

def detect_mitigating_factors(d: dict) -> list:
    """Hard-coded rules the Agent uses in the Grey Zone. These are the
    'mitigating factors' the brief asks for — patterns a thoughtful human
    underwriter would notice."""
    factors = []
    if d['loyalty_years_with_bank'] >= 5:
        factors.append(f"Long-term bank loyalty: {d['loyalty_years_with_bank']:.0f} years with Apex")
    if d['overdraft_freq_6m'] == 0:
        factors.append("Zero overdrafts in the last 6 months — disciplined cash management")
    if d['utility_payment_latency_days'] <= 1:
        factors.append("Pays utility bills on time or early — strong payment habit")
    if d['gps_workplace_consistency'] >= 0.85:
        factors.append("Highly consistent workplace location — employment stability signal")
    if d['social_sentiment_score'] >= 0.70:
        factors.append("Positive social/community sentiment score")
    if d['app_session_minutes_monthly'] >= 100:
        factors.append("High banking app engagement — financially attentive")
    if d['mobile_money_txns_monthly'] >= 30:
        factors.append("Active digital economy participant")
    if d['avg_balance_volatility'] <= 0.30:
        factors.append("Low balance volatility — predictable cash flow")
    if d['network_credit_score_avg'] >= 680:
        factors.append("High-quality financial network (network credit score avg ≥ 680)")
    if d['has_collateral'] == 1:
        factors.append("Provides collateral")
    return factors

def detect_aggravating_factors(d: dict) -> list:
    flags = []
    if d['overdraft_freq_6m'] >= 4:
        flags.append(f"Frequent overdrafts ({d['overdraft_freq_6m']} in 6 months)")
    if d['utility_payment_latency_days'] >= 10:
        flags.append(f"Chronically late utility payments ({d['utility_payment_latency_days']:.0f} days avg)")
    if d['credit_score'] < 550:
        flags.append(f"Low credit score ({d['credit_score']})")
    if d['existing_debts_usd'] / (d['monthly_income_usd']*12 + 1) > 0.40:
        flags.append("Debt-to-income ratio above 40%")
    if d['avg_balance_volatility'] >= 1.0:
        flags.append("Very volatile account balance")
    if d['employment_years'] < 1.0:
        flags.append("Less than 1 year of employment history")
    return flags

def generate_letter(name: str, decision: str, prob_paid: float,
                    mitigators: list, aggravators: list, loan_amount: float,
                    override_note: str = "") -> str:
    """Plain-language letter. We use a template (works offline). If
    ANTHROPIC_API_KEY is set, we upgrade to an LLM-polished version."""
    today = datetime.now().strftime("%B %d, %Y")
    pd_pct = (1 - prob_paid) * 100

    if decision == "APPROVE":
        body = f"""We are pleased to inform you that your loan application with Apex Global Bank for USD {loan_amount:,.0f} has been **APPROVED**.

After a careful review of your financial profile and banking behavior, our risk team determined that you meet our criteria for the Emerging Market Entrepreneurs loan program. The factors that supported your approval include:

{chr(10).join('• ' + m for m in mitigators[:5]) if mitigators else '• A solid overall credit profile.'}

Our records indicate an estimated probability of default of {pd_pct:.1f}%, which is within our acceptable risk threshold for this product.

A relationship manager will contact you within 2 business days to finalize the loan agreement and disbursement schedule.

Welcome to the program. We look forward to supporting your business journey."""
    elif decision == "DENY":
        body = f"""Thank you for applying to the Apex Global Bank Emerging Market Entrepreneurs loan program for USD {loan_amount:,.0f}.

After careful review, we are unable to approve your application at this time. Our decision is based on the following factors:

{chr(10).join('• ' + a for a in aggravators[:5]) if aggravators else '• Insufficient risk profile match for this product.'}

Our analysis estimates a probability of default of {pd_pct:.1f}%, which exceeds our risk threshold for this loan product.

This decision does **not** prevent you from re-applying in the future. We would recommend focusing on the following before re-applying:

• Reducing existing debts and avoiding overdrafts for 6+ consecutive months  
• Establishing consistent on-time utility and bill payments  
• Building a longer banking relationship history with Apex

You have the right to request a review of this decision. Please contact our Customer Care line within 30 days of this letter."""
    else:  # GREY ZONE → conditional offer
        body = f"""Thank you for applying to the Apex Global Bank Emerging Market Entrepreneurs loan program for USD {loan_amount:,.0f}.

Your application has been escalated to our **Conditional Review** track. While certain traditional indicators in your profile fall below our standard thresholds, our behavioral analysis has identified meaningful mitigating factors:

{chr(10).join('• ' + m for m in mitigators[:5])}

We estimate a probability of default of {pd_pct:.1f}%, which falls within our Grey Zone (40–60%). Rather than declining your application outright, we are prepared to offer a **conditional approval** subject to one of the following options:

• A reduced principal of USD {loan_amount*0.6:,.0f} on the same term, **OR**  
• The full requested amount with a co-signer or partial collateral

A relationship manager will contact you within 3 business days to discuss these options.

This conditional path exists because we believe behavioral signals — like your banking history with us — tell a story numbers alone cannot capture."""

    if override_note:
        body += f"\n\n**Loan Officer Note:** {override_note}"

    return f"""**APEX GLOBAL BANK**  
*Risk Management Division*  
{today}

Dear {name},

{body}

Sincerely,

**Risk Management Office**  
Apex Global Bank  

---  
*This letter was prepared with the assistance of Apex Credit Sentinel™ and reviewed by a Loan Officer in accordance with our Human-in-the-Loop policy.*"""


# Optional LLM polish using Anthropic API if key is set
def maybe_polish_with_claude(letter_md: str, decision: str) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return letter_md
    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)
        msg = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1200,
            messages=[{
                "role": "user",
                "content": (
                    "Rewrite this bank decision letter to be warmer, clearer, "
                    "and more empathetic — while keeping ALL facts (amounts, "
                    "percentages, conditions, reasons) exactly as stated. "
                    "Keep it concise (≤300 words), preserve the markdown "
                    "headers and bullet structure. Decision type: "
                    f"{decision}. Letter:\n\n{letter_md}"
                )
            }]
        )
        return msg.content[0].text
    except Exception as e:
        st.warning(f"LLM polish skipped: {e}")
        return letter_md


# ─────────────────────────────────────────────────────────────────────────────
# Main panel — run the protocol
# ─────────────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([2, 1])

with col_right:
    st.markdown("### 🧭 Agent Protocol")
    st.markdown("""
<div class='protocol-box'>
1. <b>INTAKE</b> — read borrower profile<br>
2. <b>PREDICT</b> — query best model<br>
3. <b>REASON</b> — if 40% ≤ P(default) ≤ 60%, search mitigating factors<br>
4. <b>EXPLAIN</b> — generate decision letter
</div>
    """, unsafe_allow_html=True)
    st.markdown("### ⚖️ Decision Thresholds")
    st.markdown("""
- **P(default) < 40%** → AUTO-APPROVE  
- **40% ≤ P(default) ≤ 60%** → GREY ZONE — invoke reasoning  
- **P(default) > 60%** → AUTO-DENY
    """)
    st.markdown("### 🔬 Model in Production")
    st.metric("Model", meta['winning_model'])
    st.metric("AUC-ROC", f"{meta['metrics']['AUC_ROC']}")
    st.metric("False Positive Rate", f"{meta['metrics']['False_Positive_Rate']:.1%}")
    st.metric("Test-set Profit", f"${meta['metrics']['Profitability_USD']:,.0f}")

with col_left:
    if not submitted:
        st.info("👈 Select a sample profile or enter borrower details in the sidebar, "
                "then click **Run Apex Sentinel Agent**.")
        st.markdown("### 🎯 Why this product exists")
        st.markdown(
            "Emerging-market entrepreneurs are routinely declined by legacy credit "
            "models because they lack thick traditional credit files. Apex Credit "
            "Sentinel™ reads **behavioral signals** — bank loyalty, on-time utility "
            "payments, app engagement, balance volatility, network quality — to "
            "find creditworthy borrowers that conventional models miss."
        )
        st.markdown("**Try the ⭐ Borderline Case** to see the agent rescue a borrower "
                    "who looks bad on paper but has a hidden strength.")
    else:
        # ── STEP 1: INTAKE ────────────────────────────────────────────────
        intake = dict(
            age=age, monthly_income_usd=monthly_income_usd,
            employment_years=employment_years, existing_debts_usd=existing_debts_usd,
            loan_amount_usd=loan_amount_usd, loan_term_months=loan_term_months,
            credit_score=credit_score, num_dependents=num_dependents,
            education_level=education_level, has_collateral=has_collateral,
            app_session_minutes_monthly=app_session_minutes_monthly,
            utility_payment_latency_days=utility_payment_latency_days,
            mobile_money_txns_monthly=mobile_money_txns_monthly,
            social_sentiment_score=social_sentiment_score,
            overdraft_freq_6m=overdraft_freq_6m,
            avg_balance_volatility=avg_balance_volatility,
            gps_workplace_consistency=gps_workplace_consistency,
            loyalty_years_with_bank=loyalty_years_with_bank,
            network_credit_score_avg=network_credit_score_avg,
            ecommerce_purchase_diversity=ecommerce_purchase_diversity,
        )

        with st.status("Running Apex Sentinel protocol...", expanded=True) as status:
            st.write("**STEP 1 — INTAKE**: borrower profile loaded ✓")

            # ── STEP 2: PREDICT ───────────────────────────────────────────
            X_borrower = build_borrower_df(intake)
            prob_paid = float(model.predict_proba(X_borrower)[0, 1])
            prob_default = 1 - prob_paid
            st.write(f"**STEP 2 — PREDICT**: P(default) = **{prob_default:.1%}**, "
                     f"P(paid) = {prob_paid:.1%} ✓")

            # ── STEP 3: REASON ────────────────────────────────────────────
            in_grey_zone = 0.40 <= prob_default <= 0.60
            mitigators = detect_mitigating_factors(intake)
            aggravators = detect_aggravating_factors(intake)

            if in_grey_zone:
                st.write(f"**STEP 3 — REASON**: 🟡 GREY ZONE entered. "
                         f"Searching for mitigating factors...")
                st.write(f"   → Found **{len(mitigators)}** mitigating factor(s) and "
                         f"**{len(aggravators)}** aggravating factor(s)")
                decision = "GREY"
            elif prob_default < 0.40:
                st.write(f"**STEP 3 — REASON**: 🟢 Low risk — auto-approve path")
                decision = "APPROVE"
            else:
                st.write(f"**STEP 3 — REASON**: 🔴 High risk — auto-deny path")
                decision = "DENY"

            # ── STEP 4: EXPLAIN ───────────────────────────────────────────
            st.write("**STEP 4 — EXPLAIN**: generating decision letter ✓")
            status.update(label="✅ Protocol complete", state="complete", expanded=False)

        # ── Decision banner ──────────────────────────────────────────────
        if decision == "APPROVE":
            st.markdown(f"""
<div class='decision-approve'>
<h3 style='margin:0;'>🟢 RECOMMENDATION: APPROVE</h3>
<p style='margin:0.4rem 0 0 0;'>P(default) = {prob_default:.1%}  ·  Loan: USD {loan_amount_usd:,.0f}</p>
</div>
            """, unsafe_allow_html=True)
        elif decision == "DENY":
            st.markdown(f"""
<div class='decision-deny'>
<h3 style='margin:0;'>🔴 RECOMMENDATION: DENY</h3>
<p style='margin:0.4rem 0 0 0;'>P(default) = {prob_default:.1%}  ·  Loan: USD {loan_amount_usd:,.0f}</p>
</div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class='decision-grey'>
<h3 style='margin:0;'>🟡 RECOMMENDATION: CONDITIONAL APPROVAL (Grey Zone)</h3>
<p style='margin:0.4rem 0 0 0;'>P(default) = {prob_default:.1%}  ·  Loan: USD {loan_amount_usd:,.0f}  ·  
{len(mitigators)} mitigating factor(s) found</p>
</div>
            """, unsafe_allow_html=True)

        # ── Factor breakdown ─────────────────────────────────────────────
        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown("#### ✅ Mitigating Factors")
            if mitigators:
                for m in mitigators:
                    st.markdown(f"- {m}")
            else:
                st.caption("None detected.")
        with fc2:
            st.markdown("#### ⚠️ Aggravating Factors")
            if aggravators:
                for a in aggravators:
                    st.markdown(f"- {a}")
            else:
                st.caption("None detected.")

        # ── Human-in-the-loop override ───────────────────────────────────
        st.markdown("---")
        st.markdown("### 👤 Human-in-the-Loop Override")
        override = st.radio(
            "Final decision (Loan Officer):",
            options=[f"Accept agent recommendation ({decision})",
                     "Override → APPROVE", "Override → DENY"],
            horizontal=True,
        )
        officer_note = st.text_input("Officer note (optional)",
                                     placeholder="Reason for override or special instruction...")
        final_decision = decision
        if "APPROVE" in override and decision != "APPROVE":
            final_decision = "APPROVE"
        elif "DENY" in override and decision != "DENY":
            final_decision = "DENY"

        # ── Decision letter ──────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### ✉️ Decision Letter to Borrower")
        letter = generate_letter(name, final_decision, prob_paid,
                                 mitigators, aggravators, loan_amount_usd,
                                 officer_note)

        use_llm = st.checkbox(
            "Polish letter with Claude (requires ANTHROPIC_API_KEY env var)",
            value=False,
        )
        if use_llm:
            with st.spinner("Polishing with Claude..."):
                letter = maybe_polish_with_claude(letter, final_decision)

        st.markdown(letter)
        st.download_button(
            "📥 Download letter (Markdown)",
            data=letter,
            file_name=f"decision_letter_{name.replace(' ', '_')}.md",
            mime="text/markdown",
        )

        # ── Audit trail ──────────────────────────────────────────────────
        with st.expander("🧾 Audit trail (JSON)"):
            audit = {
                "timestamp": datetime.now().isoformat(),
                "applicant": name,
                "model": meta['winning_model'],
                "prob_default": round(prob_default, 4),
                "prob_paid": round(prob_paid, 4),
                "agent_recommendation": decision,
                "final_decision": final_decision,
                "officer_overrode": final_decision != decision,
                "officer_note": officer_note,
                "mitigating_factors": mitigators,
                "aggravating_factors": aggravators,
                "borrower_features": intake,
            }
            st.json(audit)
