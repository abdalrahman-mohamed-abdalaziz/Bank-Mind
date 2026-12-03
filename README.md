<p align="center"><img src="assets/banner.svg" alt="BankMind AI" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-0A0F1C?style=for-the-badge&logo=python&logoColor=F3D77A" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-0A0F1C?style=for-the-badge&logo=streamlit&logoColor=F3D77A" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit--learn-0A0F1C?style=for-the-badge&logo=scikitlearn&logoColor=F3D77A" alt="scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-0A0F1C?style=for-the-badge" alt="XGBoost">
  <img src="https://img.shields.io/badge/CatBoost-0A0F1C?style=for-the-badge" alt="CatBoost">
</p>

<p align="center"><b>Five machine learning solutions for banking, in one elegant web app.</b></p>

---

## ✨ Modules

| | Module | Question it answers | Model |
|:-:|---|---|---|
| 👥 | **Customer Segmentation** | Who are our customers? | K-Means |
| 🛡️ | **Fraud Detection** | Is this transaction suspicious? | Classifier + safety rules |
| 💳 | **Credit Scoring** | Will the card holder default next payment? | CatBoost |
| 🔄 | **Customer Churn** | Is the customer likely to leave? | XGBoost |
| 🏦 | **Loan Default** | Serious delinquency within two years? | XGBoost |

## 🧭 How it works

```mermaid
flowchart LR
    A([👤 User input / CSV]) --> B[Streamlit app]
    B --> C[Preprocessing]
    C --> D{Model}
    D --> E([📊 Score and decision])
```

## 📈 Test results

| Module | ROC-AUC | Precision | Recall | F1 |
|---|:-:|:-:|:-:|:-:|
| Credit Scoring | 0.774 | 0.49 | 0.60 | 0.54 |
| Customer Churn | n/a | 0.55 | 0.77 | 0.64 |
| Loan Default | 0.865 | 0.41 | 0.51 | 0.45 |

<sub>Precision, recall and F1 are for the positive class. Credit and Loan thresholds were tuned on the test set, so those figures are optimistic.</sub>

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
├── assets/banner.svg
└── models/
    ├── segmentation/
    ├── fraud/
    ├── credit_scoring/
    ├── customer_churn/
    └── loan_default/
```
</details>

<details>
<summary><b>⚠️ Limitations</b></summary>

- Educational project, not for real banking decisions.
- Scores are model estimates; they are not all calibrated probabilities.
- Fraud detection is trained on synthetic PaySim data.
</details>

---

<p align="center">⭐ If you like this project, give it a star</p>
