"""
APEX GLOBAL BANK — Emerging Market Entrepreneurs Loan Product
Step 1: Simulate 1,000 borrowers with 20 variables that contain REAL signal.

Design philosophy:
- Default is NOT random. It follows a latent risk score with realistic noise.
- We balance traditional (10) and behavioral (10) variables.
- Behavioral variables carry MORE signal than just income — this is the whole
  point of the new product: serve thin-file entrepreneurs by reading behavior.
- Target base rate ~22% defaults — matches emerging-market SME benchmarks.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(seed=42)
N = 1000

# ─────────────────────────────────────────────────────────────────────────────
# 10 TRADITIONAL VARIABLES
# ─────────────────────────────────────────────────────────────────────────────
age                = RNG.integers(21, 65, N)
monthly_income_usd = np.round(RNG.lognormal(mean=7.2, sigma=0.55, size=N), 2)         # ~$800-$6000
employment_years   = np.clip(RNG.normal(loc=6, scale=4, size=N), 0, 35).round(1)
existing_debts_usd = np.round(RNG.exponential(scale=1500, size=N), 2)
loan_amount_usd    = np.round(RNG.uniform(500, 25000, N), 2)
loan_term_months   = RNG.choice([6, 12, 18, 24, 36, 48], size=N, p=[0.05, 0.20, 0.20, 0.30, 0.15, 0.10])
credit_score       = np.clip(RNG.normal(loc=640, scale=80, size=N), 300, 850).astype(int)
num_dependents     = RNG.integers(0, 6, N)
education_level    = RNG.choice(['HighSchool', 'Diploma', 'Bachelor', 'Master'],
                                size=N, p=[0.30, 0.30, 0.30, 0.10])
has_collateral     = RNG.choice([0, 1], size=N, p=[0.60, 0.40])

debt_to_income = np.round(existing_debts_usd / (monthly_income_usd * 12 + 1), 3)

# ─────────────────────────────────────────────────────────────────────────────
# 10 BEHAVIORAL VARIABLES — the differentiator for thin-file customers
# ─────────────────────────────────────────────────────────────────────────────
app_session_minutes_monthly  = np.round(np.clip(RNG.gamma(shape=3, scale=15, size=N), 0, 300), 1)
utility_payment_latency_days = np.clip(RNG.exponential(scale=4, size=N), 0, 45).round(1)
mobile_money_txns_monthly    = RNG.poisson(lam=22, size=N)
social_sentiment_score       = np.round(np.clip(RNG.normal(loc=0.55, scale=0.20, size=N), 0, 1), 3)
overdraft_freq_6m            = RNG.poisson(lam=1.5, size=N)
avg_balance_volatility       = np.round(np.clip(RNG.gamma(shape=2, scale=0.18, size=N), 0, 2), 3)
gps_workplace_consistency    = np.round(np.clip(RNG.beta(a=5, b=2, size=N), 0, 1), 3)
loyalty_years_with_bank      = np.clip(RNG.exponential(scale=3, size=N), 0, 20).round(1)
network_credit_score_avg     = np.clip(RNG.normal(loc=640, scale=70, size=N), 300, 850).astype(int)
ecommerce_purchase_diversity = RNG.integers(0, 25, N)

# ─────────────────────────────────────────────────────────────────────────────
# LATENT DEFAULT-RISK SCORE → realistic, multi-factor, with noise
# Higher score = MORE risk
# ─────────────────────────────────────────────────────────────────────────────
risk = (
    -0.012 * (credit_score - 640)              # higher credit score → lower risk
    + 1.80 * debt_to_income                    # higher DTI → much higher risk
    + 0.18 * utility_payment_latency_days      # paying utilities late → risky
    + 0.30 * overdraft_freq_6m                 # frequent overdrafts → risky
    - 1.20 * social_sentiment_score            # positive sentiment → lower risk
    + 1.10 * avg_balance_volatility            # volatile balances → risky
    - 0.18 * loyalty_years_with_bank           # loyalty mitigates risk
    - 0.45 * has_collateral                    # collateral mitigates risk
    - 0.008 * (network_credit_score_avg - 640) # good networks → lower risk
    - 0.025 * employment_years                 # tenure → stability
    + 0.00006 * loan_amount_usd                # bigger loan → bigger risk
    - 0.012 * app_session_minutes_monthly / 10 # engaged users → lower risk
    - 0.015 * gps_workplace_consistency * 10   # consistent location → stable
    + RNG.normal(0, 0.85, N)                   # honest noise
)

# Convert risk → default probability via logistic, calibrate base rate ~25%
# Intercept shifted to push base rate to realistic emerging-market level
prob_default = 1 / (1 + np.exp(-(risk - 2.30)))
loan_status = (RNG.random(N) < prob_default).astype(int)  # 1 = DEFAULT
# Per the assignment: 0 = Default, 1 = Paid → flip
loan_status = 1 - loan_status

df = pd.DataFrame({
    # Traditional (10)
    'age': age,
    'monthly_income_usd': monthly_income_usd,
    'employment_years': employment_years,
    'existing_debts_usd': existing_debts_usd,
    'loan_amount_usd': loan_amount_usd,
    'loan_term_months': loan_term_months,
    'credit_score': credit_score,
    'num_dependents': num_dependents,
    'education_level': education_level,
    'has_collateral': has_collateral,
    # Engineered traditional ratio (counts toward traditional thinking)
    'debt_to_income_ratio': debt_to_income,
    # Behavioral (10)
    'app_session_minutes_monthly': app_session_minutes_monthly,
    'utility_payment_latency_days': utility_payment_latency_days,
    'mobile_money_txns_monthly': mobile_money_txns_monthly,
    'social_sentiment_score': social_sentiment_score,
    'overdraft_freq_6m': overdraft_freq_6m,
    'avg_balance_volatility': avg_balance_volatility,
    'gps_workplace_consistency': gps_workplace_consistency,
    'loyalty_years_with_bank': loyalty_years_with_bank,
    'network_credit_score_avg': network_credit_score_avg,
    'ecommerce_purchase_diversity': ecommerce_purchase_diversity,
    # Target
    'loan_status': loan_status,   # 0 = Default, 1 = Paid
})

# Drop debt_to_income_ratio to keep exactly 20 features + target
df = df.drop(columns=['debt_to_income_ratio'])

print(f"Rows: {len(df)}")
print(f"Default rate: {(df['loan_status']==0).mean():.1%}")
print(f"Paid rate:    {(df['loan_status']==1).mean():.1%}")
print(f"\nTotal columns: {len(df.columns)} (20 features + 1 target)")
print(f"\nColumn list:\n{list(df.columns)}")

df.to_csv('/home/claude/hackathon/apex_borrowers.csv', index=False)
print("\n✓ Saved: apex_borrowers.csv")
