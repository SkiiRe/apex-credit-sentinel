# 🎤 Shark-Tank Pitch — Apex Credit Sentinel™

**Total time: 5 minutes** · 2-person team · Live agent demo

---

## ⏱️ SLOT 1 — The Hook  (0:00 – 0:30)

> **"Every year, Apex Global Bank rejects three out of four loan applications
> from emerging-market entrepreneurs — not because they're bad borrowers, but
> because our 50-year-old credit models can't *read* them. We're here to fix
> that. Meet Apex Credit Sentinel: an agentic AI credit officer that finds
> the creditworthy borrowers our spreadsheets miss."**

*Pause. Smile. Click to next slide.*

---

## ⏱️ SLOT 2 — The Insight  (0:30 – 1:15)

> **"The problem isn't a missing data point — it's a missing *paradigm*.
> Traditional credit scoring asks: 'How much do you earn, what's your credit
> score, do you have collateral?' For thin-file customers, those questions
> have no good answer. So we asked a different question: **'How do you
> behave?'**"**

> **"We engineered 20 variables — 10 traditional, 10 behavioral. The
> behavioral ones include things our legacy system never sees: utility-bill
> payment latency, banking-app engagement, balance volatility, GPS
> workplace consistency, transaction-network credit quality, and crucially —
> long-term loyalty to Apex itself."**

*Hold up the Data Dictionary PDF or show it on screen.*

---

## ⏱️ SLOT 3 — The Model  (1:15 – 2:15)

> **"We trained three classifiers — Logistic Regression, Decision Tree, and
> Random Forest. But here's the manager-grade twist: we didn't just pick the
> one with the highest accuracy. We invented a **Profitability Index** —
> dollars earned from approved-good loans, minus dollars lost from
> approved-bad loans."**

*Show the dashboard table on screen.*

> **"Random Forest had the best recall. Decision Tree was the most
> interpretable. But Logistic Regression — the simplest model — printed
> **$335,000** of profit on a 300-borrower test portfolio while keeping the
> False Positive Rate at just 21%. That's our winner. Simple beats fancy
> when simple is calibrated correctly."**

> **"As a bonus: Logistic Regression is fully interpretable. Every decision
> our agent makes can be explained to a regulator. That's not a nice-to-have
> — for retail lending, it's the law."**

---

## ⏱️ SLOT 4 — The LIVE DEMO  (2:15 – 4:15) ⭐ THE WIN

*Switch to the deployed Streamlit app. Full-screen browser.*

> **"Now let me show you the agent in action. We're going to walk three
> borrowers through it — Maria, Carlos, and Amara."**

**🟢 Maria** *(0:25)* — Load profile → Run.
> *"Maria has a 735 credit score, six years with us, never overdrawn,
> requesting $5,000 for inventory. The agent intakes, predicts a 0.5%
> probability of default, classifies as low-risk, and auto-approves.
> Total time: under a second."*

**🔴 Carlos** *(0:25)* — Load profile → Run.
> *"Carlos is the textbook bad case: 480 credit score, six overdrafts in six
> months, 22-day average bill latency, asking for $18,000. The agent
> predicts default and auto-denies — and crucially, generates a letter
> explaining exactly **why**, with constructive guidance on how to qualify
> next time. No black box."*

**🟡 Amara — the borderline case** *(0:50)* — Load profile → Run.
> *"Now watch this. Amara has a 505 credit score, $4,000 in existing debts,
> no collateral, less than a year of formal employment. Every traditional
> indicator says **decline**. But —"*

*Point at the screen as the protocol runs.*

> *"— the agent's model predicts a 58% probability of default. That lands in
> the **Grey Zone** — between 40% and 60%. And here's where the agent does
> something a spreadsheet can't: it pauses, and **reasons**."*

> *"It surfaces seven mitigating factors: six years of bank loyalty.
> Punctual utility payments. High app engagement. Active mobile money use.
> Stable workplace GPS. Healthy spending diversity. Manageable balance
> volatility."*

> *"And instead of declining her, the agent proposes a **conditional
> approval**: reduced principal of $8,400, OR full amount with a co-signer.
> It writes the letter. The loan officer reviews it, can override either
> way, and adds a note. The decision is logged with a full audit trail."*

*Pause. Let it land.*

> **"That borrower would have been auto-declined under our current system.
> Apex Credit Sentinel just saved her — and her business — and earned the
> bank a profitable loan."**

---

## ⏱️ SLOT 5 — Closing  (4:15 – 5:00)

> **"To recap. Apex Credit Sentinel delivers three things our current system
> doesn't:**
>
> **1. It expands our addressable market — thin-file customers who are
>     actually creditworthy.**
> **2. It keeps the human in the loop — every Grey-Zone decision gets a
>     loan officer review and a borrower-facing explanation.**
> **3. It compounds. Every decision feeds back into the model. Every
>     override teaches it. In six months, the Grey Zone will shrink, and
>     our profitability per borrower will rise."**

> **"Two of us. Three hours. One agent. **$335,000 in modeled portfolio
> profit, 21% false-positive rate, full audit trail, hosted live.** Thank
> you — questions?"**

---

## 🛡️ Judge Q&A — Anticipated Questions

### Q: "Why isn't the Random Forest your winner? It had higher recall."
> Recall isn't free. Random Forest's FPR was almost double Logistic
> Regression's — it approved nearly twice as many bad loans. On our
> Profitability Index, that wiped out $150K of interest income. We
> chose dollars over recall.

### Q: "How did you handle class imbalance?"
> Our base default rate is 29.5% — not catastrophic, but skewed. We used
> `class_weight='balanced'` in every model so the loss function doesn't
> get lazy and just predict the majority class. We also stratified the
> train/test split so both sets share the same default rate.

### Q: "Aren't behavioral features a privacy nightmare? GPS? Social sentiment?"
> Every behavioral feature in our model has a consent path. GPS is opt-in
> through the banking app. Social sentiment uses aggregated, anonymized
> signals — never named accounts. We exclude all protected attributes
> (gender, ethnicity, religion). And every decision is auditable and
> explainable — that's a regulatory feature, not a marketing slide.

### Q: "What's your false positive cost? How sensitive is the threshold?"
> At our current threshold (0.5 cutoff), FPR is 21.3%. If we tighten to
> 0.6, FPR drops to ~12% but we lose ~30% of approved-good loans —
> profitability falls. Our threshold isn't sacred; it's a business
> decision we can re-tune monthly. The agent's Grey Zone (40–60%) gives
> us a built-in pressure valve for marginal cases without re-training.

### Q: "What about bias? Won't this discriminate against new customers?"
> Loyalty *is* a feature — but it's not the only one. The borderline-case
> demo (Amara) had a low credit score and a high debt-to-income ratio —
> exactly the profile a biased model would auto-reject. Our agent
> *rescued* her by reading behavioral signals. The bias direction is
> actually the opposite of what conventional models do: we *find* good
> borrowers in segments the old system ignores.

### Q: "Why a No-Code agent if you wrote all this code?"
> The brief asked for a No-Code-style **decision protocol** that a Loan
> Officer can follow and audit. We built that protocol — Intake →
> Predict → Reason → Explain — and wrapped it in a UI that requires zero
> code from the officer. The model runs underneath, but the officer
> never sees Python. From their seat, it *is* no-code.

### Q: "What's next?"
> Three things. First, the agent should call an LLM in the Grey Zone to
> propose *novel* mitigating factors beyond our hard-coded rules — we've
> wired the Claude API call already, just needs an env var. Second,
> active learning: every officer override is a labeled training point.
> Third, multi-product: same agent, different product threshold tables.

---

## 🎯 Roles (2-person team)

- **Person A** drives the pitch (Slots 1, 2, 3, 5) and answers Q&A.
- **Person B** drives the live demo (Slot 4) — keyboard on screen, narrates
  what the agent is doing as it does it.

**The Grey-Zone moment (Amara) is the single most important 50 seconds in the whole pitch.** Rehearse it.
