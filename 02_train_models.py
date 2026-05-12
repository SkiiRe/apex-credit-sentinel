"""
APEX GLOBAL BANK — Step 2: Model Comparison
Train Logistic Regression, Decision Tree, Random Forest.
Report AUC-ROC, False Positive Rate, and a Profitability Index designed
for non-technical executives.

Profitability formula (per the brief):
    Profit = (TP × Interest_Earned_Per_Loan) − (FP × Loan_Principal_Lost)

Interpretation in our context:
    - TP = Predicted "Paid" AND actually Paid → bank earns interest
    - FP = Predicted "Paid" BUT actually Defaulted → bank loses principal
    - TN = Predicted "Default" AND actually Default → loan refused, no loss
    - FN = Predicted "Default" BUT actually Paid → missed opportunity (no $ loss, but lost growth)
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, confusion_matrix,
                             roc_curve, classification_report)

OUT = Path('/home/claude/hackathon')

# ─────────────────────────────────────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_csv(OUT / 'apex_borrowers.csv')
print(f"Loaded {len(df)} rows, {df.shape[1]} columns")
print(f"Default rate: {(df['loan_status']==0).mean():.1%}")

y = df['loan_status']  # 1 = Paid, 0 = Default
X = df.drop(columns=['loan_status'])

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = ['education_level']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# ─────────────────────────────────────────────────────────────────────────────
# Build preprocessor (one-hot education_level, scale numerics for LR)
# ─────────────────────────────────────────────────────────────────────────────
pre_scaled = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols),
])
pre_unscaled = ColumnTransformer([
    ('num', 'passthrough', numeric_cols),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols),
])

models = {
    'Logistic Regression': Pipeline([
        ('pre', pre_scaled),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced',
                                   solver='liblinear', random_state=42))
    ]),
    'Decision Tree': Pipeline([
        ('pre', pre_unscaled),
        ('clf', DecisionTreeClassifier(max_depth=5, min_samples_leaf=20,
                                       class_weight='balanced', random_state=42))
    ]),
    'Random Forest': Pipeline([
        ('pre', pre_unscaled),
        ('clf', RandomForestClassifier(n_estimators=300, max_depth=8,
                                       min_samples_leaf=10, n_jobs=-1,
                                       class_weight='balanced', random_state=42))
    ]),
}

# ─────────────────────────────────────────────────────────────────────────────
# Profitability Index — manager-grade metric
# ─────────────────────────────────────────────────────────────────────────────
# Assumptions baked into the formula (these go in the report):
#   - Avg loan principal in our portfolio:        $X_test['loan_amount_usd'].mean()
#   - Annual interest rate:                       18% (emerging market SME rate)
#   - Avg loan term:                              ~24 months
#   - Approx interest earned per paid loan:       principal × 0.18 × (term_months/12)
#   - Loss per defaulted loan:                    full principal (worst case, no recovery)
#
def profitability(y_true, y_pred, test_df):
    """Dollar P&L if we deployed this model on the test portfolio."""
    interest_rate_annual = 0.18
    profit = 0.0
    tp_count = fp_count = 0
    for actual, pred, principal, term in zip(
        y_true, y_pred,
        test_df['loan_amount_usd'].values,
        test_df['loan_term_months'].values
    ):
        if pred == 1 and actual == 1:           # TP — earn interest
            interest = principal * interest_rate_annual * (term / 12)
            profit += interest
            tp_count += 1
        elif pred == 1 and actual == 0:         # FP — lose principal
            profit -= principal
            fp_count += 1
    return profit, tp_count, fp_count


# ─────────────────────────────────────────────────────────────────────────────
# Train + evaluate
# ─────────────────────────────────────────────────────────────────────────────
results = []
roc_data = {}
fitted = {}

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]   # P(Paid)

    auc = roc_auc_score(y_test, y_proba)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    # In our convention 1=Paid is the positive class.
    # FPR for the BANK = predicting Paid when actually Default (bad approvals)
    fpr_bank = fp / (fp + tn) if (fp + tn) else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    profit, n_tp, n_fp = profitability(y_test.values, y_pred, X_test)

    fpr_curve, tpr_curve, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr_curve, tpr_curve, auc)

    results.append({
        'Model': name,
        'AUC_ROC': round(auc, 3),
        'Accuracy': round(accuracy, 3),
        'Precision': round(precision, 3),
        'Recall': round(recall, 3),
        'False_Positive_Rate': round(fpr_bank, 3),
        'Profitability_USD': round(profit, 0),
        'TP': n_tp, 'FP': n_fp, 'TN': tn, 'FN': fn,
    })

res = pd.DataFrame(results).set_index('Model')
print("\n" + "="*78)
print("MANAGER DASHBOARD — Test set (300 borrowers)")
print("="*78)
print(res.to_string())

# ─────────────────────────────────────────────────────────────────────────────
# Pick the winner = highest Profitability (per the brief's hint)
# ─────────────────────────────────────────────────────────────────────────────
winner = res['Profitability_USD'].idxmax()
print(f"\n🏆 WINNER (by Profitability): {winner}")
print(f"   ${res.loc[winner, 'Profitability_USD']:,.0f}  |  "
      f"AUC = {res.loc[winner, 'AUC_ROC']}  |  "
      f"FPR = {res.loc[winner, 'False_Positive_Rate']:.1%}")

# ─────────────────────────────────────────────────────────────────────────────
# ROC curve plot
# ─────────────────────────────────────────────────────────────────────────────
plt.figure(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random (AUC = 0.5)')
plt.xlabel('False Positive Rate', fontsize=11)
plt.ylabel('True Positive Rate', fontsize=11)
plt.title('ROC Curves — Credit Default Models', fontsize=13, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / 'roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Feature importance (Random Forest gives us this for free)
# ─────────────────────────────────────────────────────────────────────────────
rf = fitted['Random Forest']
feat_names = numeric_cols + list(
    rf.named_steps['pre'].named_transformers_['cat']
      .get_feature_names_out(cat_cols)
)
importances = rf.named_steps['clf'].feature_importances_
imp_df = pd.DataFrame({'feature': feat_names, 'importance': importances})
imp_df = imp_df.sort_values('importance', ascending=True).tail(15)

plt.figure(figsize=(9, 6))
plt.barh(imp_df['feature'], imp_df['importance'], color='#2E75B6')
plt.xlabel('Importance', fontsize=11)
plt.title('Top 15 Features — Random Forest', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT / 'feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Profitability bar chart
# ─────────────────────────────────────────────────────────────────────────────
plt.figure(figsize=(8, 5))
colors = ['#C00000' if m != winner else '#2E7D32' for m in res.index]
bars = plt.bar(res.index, res['Profitability_USD'], color=colors)
plt.ylabel('Portfolio Profit (USD)', fontsize=11)
plt.title('Profitability Index — Test Portfolio (300 borrowers)',
          fontsize=13, fontweight='bold')
for bar, val in zip(bars, res['Profitability_USD']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             f'${val:,.0f}', ha='center', va='bottom', fontsize=10)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / 'profitability.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Persist winner + meta for the Agent
# ─────────────────────────────────────────────────────────────────────────────
joblib.dump(fitted[winner], OUT / 'best_model.joblib')

meta = {
    'winning_model': winner,
    'metrics': res.loc[winner].to_dict(),
    'features': X.columns.tolist(),
    'numeric_features': numeric_cols,
    'categorical_features': cat_cols,
    'education_options': sorted(df['education_level'].unique().tolist()),
    'training_default_rate': float((y == 0).mean()),
    'feature_ranges': {
        c: {'min': float(X[c].min()), 'max': float(X[c].max()),
            'median': float(X[c].median())}
        for c in numeric_cols
    },
}
with open(OUT / 'model_meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

res.to_csv(OUT / 'model_dashboard.csv')

print(f"\n✓ Saved best_model.joblib  ({winner})")
print(f"✓ Saved model_meta.json")
print(f"✓ Saved model_dashboard.csv")
print(f"✓ Saved roc_curves.png, feature_importance.png, profitability.png")
