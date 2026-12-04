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
<summary><b>👥 Customer Segmentation</b> · <i>who are our customers?</i></summary>
<br>

- **Data:** over 1 million bank transactions, summarised into 837K+ customer profiles
- **Features:** recency, frequency, spending and average balance
- **Approach:** compared K-Means and DBSCAN, then built a K-Means pipeline
- **Segments:** High-Balance, Loyal / Active, and Entry-Level (broad groups that can overlap)

</details>

<details>
<summary><b>🛡️ Fraud Detection</b> · <i>is this transaction safe?</i></summary>
<br>

- **Data:** 6.3M+ synthetic PaySim transactions
- **Features:** balance changes, amount-to-balance ratio, emptied account, hour of day
- **Approach:** time-based data split with XGBoost
- **Extra:** transparent safety rules that can raise the risk level

</details>

<details>
<summary><b>💳 Credit Scoring</b> · <i>will the card holder pay?</i></summary>
<br>

- **Data:** 30K credit card customers with six months of payment history
- **Preparation:** removed duplicates, grouped rare categories, limited extreme values
- **Approach:** compared XGBoost and CatBoost, then chose CatBoost

</details>

<details>
<summary><b>🔄 Customer Churn</b> · <i>who may leave?</i></summary>
<br>

- **Data:** 165K+ bank customers
- **Compared:** Logistic Regression, Decision Tree, Random Forest, KNN, XGBoost, LightGBM, CatBoost
- **Approach:** weighted XGBoost to catch more of the customers who leave

</details>

<details>
<summary><b>🏦 Loan Default</b> · <i>who may fall behind?</i></summary>
<br>

- **Data:** 150K borrowers
- **Preparation:** filled missing values, fixed error codes and outliers
- **Compared:** Logistic Regression, XGBoost, AdaBoost, undersampling, SMOTE
- **Approach:** weighted XGBoost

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
