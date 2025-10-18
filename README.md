# 📘 Home Credit Default Risk — Feature Engineering & Modeling

This project focuses on building a robust **credit default prediction model** using the [Home Credit Default Risk dataset (Kaggle)](https://www.kaggle.com/c/home-credit-default-risk).  
The pipeline includes **feature engineering**, **temporal stability features**, **behavior aggregation**, and **multiple model baselines** (Logistic Regression, Random Forest, MLP, XGBoost, LightGBM with K-Fold).

---

## 🧩 1. Project Overview

### Workflow Summary
1. Load and optimize raw data (`application_train`, `application_test`, `bureau`, `previous_application`, etc.).
2. Engineer domain-specific features to capture applicant financial patterns.
3. Create **Temporal Stability** and **Behavior Aggregation** features to reflect consistency and financial reliability.
4. Train multiple machine learning baselines and export submission files.

---

## 🧠 2. Feature Engineering

### 2.1 Main Application Features (`get_apps_processed`)
| Feature | Description |
|----------|--------------|
| `APPS_EXT_SOURCE_MEAN` | Mean of external credit scores (EXT_SOURCE_1–3) to capture average trust level. |
| `APPS_EXT_SOURCE_STD` | Variability among external scores — stability indicator of applicant profile. |
| `APPS_ANNUITY_CREDIT_RATIO` | Ratio between loan annuity and credit amount — repayment pressure. |
| `APPS_GOODS_CREDIT_RATIO` | Goods price divided by credit amount — credit coverage. |
| `APPS_ANNUITY_INCOME_RATIO` | Loan annuity vs income — debt burden. |
| `APPS_CREDIT_INCOME_RATIO` | Credit amount vs income — credit exposure level. |
| `APPS_GOODS_INCOME_RATIO` | Goods price vs income — financial affordability. |
| `APPS_CNT_FAM_INCOME_RATIO` | Income per family member — household financial support. |
| `APPS_EMPLOYED_BIRTH_RATIO` | Employment duration relative to age — career stability. |
| `APPS_INCOME_EMPLOYED_RATIO` | Income per employed day — productivity metric. |
| `APPS_INCOME_BIRTH_RATIO` | Income per life day — lifetime earning power. |
| `APPS_CAR_BIRTH_RATIO` | Car ownership age vs age — asset acquisition timeline. |
| `APPS_CAR_EMPLOYED_RATIO` | Car age vs employment years — financial maturity. |

---

### 2.2 Previous Application Features (`get_prev_processed` / `get_prev_agg`)
| Feature | Description |
|----------|--------------|
| `PREV_CREDIT_DIFF` | Difference between applied and granted credit — negotiation margin. |
| `PREV_GOODS_DIFF` | Difference between applied amount and goods price. |
| `PREV_CREDIT_APPL_RATIO` | Granted credit vs applied credit — approval generosity. |
| `PREV_GOODS_APPL_RATIO` | Goods value vs applied credit — collateral adequacy. |
| `PREV_DAYS_LAST_DUE_DIFF` | Gap between last due dates — repayment timeline deviation. |
| `PREV_INTERESTS_RATE` | Estimated effective interest per payment. |
| `PREV_REFUSED_RATIO` | Rejected applications proportion — approval reliability. |

---

### 2.3 Bureau & Bureau Balance Features (`get_bureau_agg`)
| Feature | Description |
|----------|--------------|
| `BUREAU_CREDIT_DEBT_RATIO` | Debt-to-credit ratio — financial leverage. |
| `BUREAU_IS_DPD`, `BUREAU_IS_DPD_OVER120` | Indicators for overdue >0 and >120 days — delinquency severity. |
| `BUREAU_BAL_IS_DPD` | Monthly overdue indicator from bureau balance. |
| `BUREAU_BAL_MONTHS_BALANCE_MIN/MAX/MEAN` | Account age range — active credit history duration. |
| `BUREAU_BAL_BUREAU_BAL_IS_DPD_MEAN/SUM` | Frequency and total overdue counts. |

---

### 2.4 POS / Installments / Credit Card Aggregations
| Table | Key Features | Description |
|--------|---------------|-------------|
| **POS_CASH_balance** | `POS_IS_DPD`, `POS_IS_DPD_OVER_120` | Overdue indicators for POS loans. |
| **installments_payments** | `AMT_DIFF`, `AMT_RATIO`, `INS_IS_DPD` | Payment difference & timeliness. |
| **credit_card_balance** | `BALANCE_LIMIT_RATIO`, `CARD_IS_DPD` | Balance usage ratio & overdue counts. |

---

## ⏳ 3. Temporal Stability Features

These features capture **how stable and consistent** a borrower’s income, age, and asset timelines are over time.

| Feature | Meaning |
|----------|----------|
| `TEMP_EMPLOYED_TO_BIRTH_RATIO` | Employment days vs age — reflects life-long career stability. |
| `TEMP_INCOME_TO_EMPLOYED_RATIO` | Income per employed day — efficiency of employment. |
| `TEMP_INCOME_TO_BIRTH_RATIO` | Income per life day — long-term earning ability. |
| `TEMP_CAR_TO_EMPLOYED_RATIO` | Car ownership age vs employment — asset acquisition rate. |
| `TEMP_INCOME_PER_EMPLOYMENT_YEAR` | Annualized income per year worked — normalized income consistency. |

---

## 📊 4. Behavior Aggregation Features

These features summarize **behavioral consistency** across past financial activities.

| Source | Feature | Description |
|---------|----------|-------------|
| **Installments Payments** | `INS_PAYMENT_RATIO_MEAN/MIN/MAX` | Average, min, and max ratio of actual vs scheduled payment — repayment discipline. |
| | `INS_DAYS_ENTRY_PAYMENT_MEAN/STD` | Mean & variability of payment timing — consistency in payment behavior. |
| **Bureau** | `BUREAU_BEHAV_IS_ACTIVE_MEAN` | Fraction of active credit accounts — portfolio engagement. |
| | `BUREAU_BEHAV_CREDIT_DAY_OVERDUE_MEAN/MAX` | Average & peak overdue days — historical delinquency. |
| | `BUREAU_BEHAV_AMT_CREDIT_SUM_MEAN/MAX/SUM` | Total active credit exposure. |
| | `BUREAU_BEHAV_AMT_CREDIT_SUM_DEBT_MEAN/MAX/SUM` | Total and average outstanding debt. |
| **Previous Applications** | `PREV_BEHAV_IS_APPROVED_MEAN` | Approval ratio of historical credit applications — approval success trend. |
| | `PREV_BEHAV_AMT_CREDIT_MEAN/MAX/SUM` | Average and total requested credit — borrowing tendency. |
| | `PREV_BEHAV_DAYS_DECISION_MEAN/MIN/MAX` | Average decision timing — processing speed or complexity. |

---

## ⚙️ 5. Model Training Overview

| Model | Description |
|--------|-------------|
| **Logistic Regression** | Baseline linear model with median imputation & scaling. |
| **Random Forest** | Non-linear ensemble with depth and balance constraints. |
| **MLP (Neural Network)** | Three-layer network (128-64-32) with ReLU & early stopping. |
| **XGBoost** | Gradient boosting with class imbalance handling (`scale_pos_weight`). |
| **LightGBM** | Efficient boosting with monotonic constraints on external scores. |
| **LightGBM K-Fold** | 5-fold bagged LightGBM with dual random seeds for robust OOF validation. |

---

## 🗂️ 6. Output Files

| File | Description |
|------|--------------|
| `submission_lr.csv` | Logistic Regression predictions. |
| `submission_rf.csv` | Random Forest predictions. |
| `submission_mlp.csv` | Neural Network predictions. |
| `submission_xgb.csv` | XGBoost predictions. |
| `submission_lgb.csv` | LightGBM predictions. |
| `submission_improved_kfold_bagged.csv` | LightGBM K-Fold averaged predictions. |
| `feature_importance.csv` | Global feature importance ranking. |
| `oof_predictions.csv` | Out-of-fold training predictions. |

---

## 🧾 7. Notes
- All monetary features are log-transformed (`log1p`) to mitigate long-tail distribution.
- Rare categories (<200 samples) are merged into `'Other'` to prevent overfitting.
- All categorical features are encoded before model training.
- Memory optimization (`reduce_mem_usage`) ensures scalability on large datasets.

---

