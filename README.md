# 🏦 Apex Credit Sentinel™

**Agentic AI Credit Scoring for Emerging Market Entrepreneurs**
*Apex Global Bank — Risk Management Division*

An end-to-end hackathon submission: synthetic data → 3-model comparison →
production-grade ML model → hosted AI agent with human-in-the-loop oversight.

---

## 🎯 The Story

Emerging-market entrepreneurs get rejected by legacy credit models because
they lack thick traditional credit files. Apex Credit Sentinel reads
**behavioral signals** — bank loyalty, on-time utility payments, app
engagement, balance volatility, network quality — to find creditworthy
borrowers that conventional models miss.

The agent follows a 4-step protocol:

```
INTAKE → PREDICT → REASON (Grey Zone only) → EXPLAIN
```

If `P(default)` lands in the 40–60% **Grey Zone**, the agent does not just
spit out a number — it searches the borrower's profile for **mitigating
factors** (long-term bank loyalty, payment punctuality, low overdraft
history) and proposes a *conditional approval* path. The loan officer
holds final say.

---

## 📦 What's in this repo

```
hackathon/
├── app.py                          # The Streamlit Agent — the demo
├── 01_simulate_data.py             # Generate 1,000 synthetic borrowers
├── 02_train_models.py              # Train + compare LR, DT, RF
├── 03_build_data_dictionary.py     # Build Deliverable #1 PDF
├── 04_build_model_report.py        # Build Deliverable #2 PDF
├── apex_borrowers.csv              # The dataset
├── best_model.joblib               # Production model (Logistic Regression)
├── model_meta.json                 # Model metadata for the agent
├── model_dashboard.csv             # Performance dashboard
├── roc_curves.png
├── profitability.png
├── feature_importance.png
├── Data_Dictionary.pdf             # 📄 Deliverable #1
├── Model_Report.pdf                # 📄 Deliverable #2
├── PITCH.md                        # 5-minute Shark-Tank script
├── requirements.txt
└── README.md
```

---

## 🚀 Hosting the Agent (external to Claude)

You have three options, ranked easiest → most production-grade.

### Option 1 — Streamlit Community Cloud  (free, ~5 minutes) ⭐ recommended

1. Push this folder to a **public GitHub repo**:
   ```bash
   cd hackathon
   git init && git add . && git commit -m "Apex Credit Sentinel"
   git branch -M main
   git remote add origin https://github.com/<YOU>/apex-credit-sentinel.git
   git push -u origin main
   ```
2. Go to **https://share.streamlit.io** → *Sign in with GitHub* → *New app*
3. Select your repo, branch `main`, main file: `app.py`
4. Click **Deploy** — done. You'll get a public URL like
   `https://apex-credit-sentinel.streamlit.app`
5. *(Optional)* In **Settings → Secrets** add:
   ```
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
   This unlocks the "Polish letter with Claude" feature.

### Option 2 — Hugging Face Spaces  (free, also ~5 minutes)

1. Go to https://huggingface.co/spaces → **Create new Space**
2. SDK: **Streamlit**, hardware: CPU basic (free)
3. Upload all files from this folder (drag-and-drop in the UI is fine)
4. The Space builds and serves automatically.

### Option 3 — Run locally on the demo laptop

```bash
pip install -r requirements.txt
streamlit run app.py
# → http://localhost:8501
```

---

## 🧪 Reproduce everything from scratch

```bash
pip install -r requirements.txt
python 01_simulate_data.py
python 02_train_models.py
python 03_build_data_dictionary.py
python 04_build_model_report.py
streamlit run app.py
```

---

## 📊 Model Performance (test set: 300 borrowers)

| Metric              | Logistic Regression | Decision Tree | Random Forest |
|---------------------|--------------------:|--------------:|--------------:|
| AUC-ROC             | **0.828**           | 0.690         | 0.800         |
| False Positive Rate | **21.3%**           | 29.2%         | 41.6%         |
| Profitability       | **$335,523**        | $112,533      | $181,897      |

The agent uses **Logistic Regression** in production:
- Highest dollar profit
- Lowest FPR (fewest bad loans approved)
- Fully interpretable for regulators
- Sub-millisecond inference

---

## 🎤 Pitch demo flow (90 seconds)

1. Open the deployed URL.
2. Sidebar → load **"🟢 Maria S. (strong applicant)"** → Run → "P(default) = 0.5% → AUTO-APPROVE"
3. Sidebar → load **"🔴 Carlos M. (high-risk applicant)"** → Run → "P(default) ~100% → AUTO-DENY"
4. Sidebar → load **"🟡 Amara O. (borderline)"** → Run → **THE MONEY SHOT**:
   - Lands in the Grey Zone (≈58% default on paper)
   - Agent surfaces 5+ mitigating factors (6-year loyalty, zero overdrafts,
     punctual utilities)
   - Generates a *Conditional Approval* letter offering reduced principal
     or co-signer path
5. Show the **Human-in-the-Loop Override** controls — Loan Officer
   accepts/overrides → letter regenerates → audit trail logs it.

See `PITCH.md` for the full 5-minute Shark-Tank script.
