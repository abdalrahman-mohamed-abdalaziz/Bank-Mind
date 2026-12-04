<p align="center"><img src="assets/banner.svg" alt="BankMind AI" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-0A0F1C?style=for-the-badge&logo=python&logoColor=F3D77A" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-0A0F1C?style=for-the-badge&logo=streamlit&logoColor=F3D77A" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit--learn-0A0F1C?style=for-the-badge&logo=scikitlearn&logoColor=F3D77A" alt="scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-0A0F1C?style=for-the-badge" alt="XGBoost">
  <img src="https://img.shields.io/badge/CatBoost-0A0F1C?style=for-the-badge" alt="CatBoost">
</p>

<h3 align="center"><a href="https://bank-mind-gakhih8bxtayyovqvcwswd.streamlit.app/">🚀 Live Demo</a></h3>

<p align="center"><b>Five machine learning solutions for banking, in one elegant web app.</b></p>

<p align="center">
  <a href="#-modules">Modules</a> •
  <a href="#-app-experience">Experience</a> •
  <a href="#-under-the-hood">Under the hood</a> •
  <a href="#-results-summary">Results</a> •
  <a href="#-quick-start">Quick start</a>
</p>

---

## 📌 Overview

**BankMind AI** is an end-to-end machine learning project that takes five banking problems from raw data to a live **Streamlit** app.

## ✨ Modules

<div align="center">

| | Module | Question it answers | Model |
|:-:|:--|:--|:--|
| 👥 | **Customer Segmentation** | Which group is this customer in? | K-Means |
| 🛡️ | **Fraud Detection** | Is this transaction suspicious? | XGBoost + safety rules |
| 💳 | **Credit Scoring** | Will the next card payment be missed? | CatBoost |
| 🔄 | **Customer Churn** | Is the customer likely to leave? | XGBoost |
| 🏦 | **Loan Default** | Serious delinquency within two years? | XGBoost |

</div>

## 🎨 App experience

- 🏠 Home page with a card for every tool
- ℹ️ About page in **English** and **Arabic**
- 👤 Instant prediction for a single customer
- 📁 Batch CSV scoring with downloadable results (all tools except Fraud Detection)
- 🌙 Custom dark and gold design

## 🧭 How it works

```mermaid
flowchart LR
    A([Input]) --> B[Preprocessing] --> C[Model] --> D([Decision])
    classDef gold fill:#121A2E,stroke:#D4AF37,stroke-width:2px,color:#F3E5B5
    class A,B,C,D gold
    linkStyle default stroke:#D4AF37,stroke-width:2px
```

## 🔬 Under the hood

<sub>Click a module to open it.</sub>

<details>
<summary><b>👥 Customer Segmentation</b></summary>
<br>

- **Data:** 1,048,567 bank transactions, turned into profiles for 837,435 customers
- **Cleaning:** removed missing values, invalid gender and birth dates, non-positive amounts, and ages outside 18 to 100
- **Features:** Recency, Frequency, Monetary, Average Balance (Age and Gender are excluded)
- **Pipeline:** log transform → standard scaling → K-Means
- **Comparison (20,000-customer sample):** K-Means K=3 (silhouette 0.263, Davies-Bouldin 1.38) and DBSCAN (silhouette 0.308, Davies-Bouldin 2.36, 6 clusters)
- **Segments:** Affluent / High-Balance, Loyal / Active Spenders, Standard / Entry-Level

> Silhouette scores are low, so the segments overlap. Treat them as broad business groups.

</details>

<details>
<summary><b>🛡️ Fraud Detection</b></summary>
<br>

- **Data:** PaySim synthetic transactions: 6,362,620 rows, 8,213 fraud (0.129%)
- **Split:** chronological (train, validation, test), keeping the real class balance
- **Engineered features:** balance errors, amount-to-balance ratio, account-emptied flag, hour of day
- **Threshold:** 0.1107, chosen on validation data using F2
- **Safety rules:** can only raise the risk level, for near-total drains and unusual cash-in, payment or debit activity

| Test metric | Value |
|---|:-:|
| Average Precision | 0.9998 |
| ROC-AUC | 0.99999 |
| Precision | 1.000 |
| Recall | 0.999 |
| False positives / False negatives | 0 / 1 (of 89,458) |

> These near-perfect scores reflect how separable PaySim is, largely through balance patterns. Real bank data would be much harder.

</details>

<details>
<summary><b>💳 Credit Scoring</b></summary>
<br>

- **Data:** 30,000 credit card customers with 6 months of repayment history
- **Cleaning:** removed duplicates, grouped undocumented categories, clipped extreme amounts
- **Compared:** XGBoost and CatBoost (ROC-AUC 0.774 and 0.776 before clipping)
- **Final:** CatBoost with clipping and scaling, threshold 0.25

</details>

<details>
<summary><b>🔄 Customer Churn</b></summary>
<br>

- **Data:** 165,034 customers, about 21% churned
- **Compared:** Logistic Regression, Decision Tree, Random Forest, KNN, XGBoost, LightGBM, CatBoost
- **Imbalance:** tried class weights and SMOTE
- **Final:** XGBoost with `scale_pos_weight=4`, favouring recall, threshold 0.50

| Model (default settings) | Accuracy | F1 (churn) |
|---|:-:|:-:|
| LightGBM | 0.866 | 0.636 |
| XGBoost | 0.864 | 0.635 |
| CatBoost | 0.865 | 0.633 |
| Random Forest | 0.858 | 0.613 |
| Decision Tree | 0.796 | 0.527 |
| Logistic Regression | 0.833 | 0.492 |
| KNN | 0.753 | 0.157 |

</details>

<details>
<summary><b>🏦 Loan Default</b></summary>
<br>

- **Data:** 150,000 borrowers (149,391 after removing duplicates), about 6.7% defaulted
- **Cleaning:** median imputation, fixed error codes 96/98 and age outliers, capped ratios
- **Engineered features:** missing-income flag, total late payments
- **Compared:** Logistic Regression, XGBoost, AdaBoost, undersampling, SMOTE
- **Final:** class-weighted XGBoost, threshold 0.80

</details>

## 📈 Results summary

| Module | ROC-AUC | What it means in practice |
|:--|:-:|:--|
| 🛡️ **Fraud Detection** | **0.999** | Catches 99.9% of fraud in the synthetic test set |
| 🔄 **Customer Churn** | **0.881** | Catches 77% of customers who leave |
| 🏦 **Loan Default** | **0.864** | Flagged borrowers default about 6× more often than average |
| 💳 **Credit Scoring** | **0.774** | Flagged customers default about 2× more often than average |

<sub>ROC-AUC measures how well a model ranks risk (0.5 is random, 1.0 is perfect).</sub>

<details>
<summary><b>Full metrics</b></summary>
<br>

| Module | ROC-AUC | Precision | Recall | F1 |
|---|:-:|:-:|:-:|:-:|
| Fraud Detection | 0.999 | 1.00 | 0.999 | 0.999 |
| Customer Churn | 0.881 | 0.55 | 0.77 | 0.64 |
| Loan Default | 0.864 | 0.43 | 0.48 | 0.45 |
| Credit Scoring | 0.774 | 0.49 | 0.60 | 0.54 |

<sub>Precision, recall and F1 are for the positive class. Credit Scoring and Loan Default thresholds were tuned on the test set, so those figures are optimistic.</sub>

</details>

## 🚀 Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

<details>
<summary><b>📂 Project structure</b></summary>

```text
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/config.toml
├── assets/banner.svg
├── models/
│   ├── segmentation/
│   ├── fraud/
│   ├── credit_scoring/
│   ├── customer_churn/
│   └── loan_default/
└── notebooks (.ipynb)
```

The app also finds model files placed directly in `models/` or next to `app.py`. Datasets are not included in the repository.
</details>

## 🛠️ Tech stack

Python · Pandas · NumPy · scikit-learn · XGBoost · CatBoost · LightGBM · imbalanced-learn · Matplotlib · Seaborn · Streamlit

> [!NOTE]
> Educational project. Results are estimates, not real banking decisions. Fraud detection is trained on synthetic data.

## 🔮 Future work

- Tune decision thresholds on a separate validation set
- Explain each prediction
- Test fraud detection on more realistic data

---

<p align="center">⭐ If you like this project, give it a star</p>
