"""BankMind AI - Streamlit app (Segmentation, Fraud, Credit Scoring, Churn, Loan Default)."""
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="BankMind AI", page_icon="🏦", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
PATHS = {
    "segmentation": BASE_DIR / "models" / "segmentation" / "segmentation_model.joblib",
    "fraud": BASE_DIR / "models" / "fraud" / "fraud_detection_bundle.joblib",
    "credit": BASE_DIR / "models" / "credit_scoring" / "credit_card_default_model.joblib",
    "churn": BASE_DIR / "models" / "customer_churn" / "customer_churn_model.joblib",
    "loan": BASE_DIR / "models" / "loan_default" / "credit_2yr_default_model.joblib",
}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@300;400;600&display=swap');
.stApp {background: radial-gradient(circle at 85% 0%, #1B2745 0%, #0A0F1C 55%); color:#EDE9DF;}
.stApp p, .stApp label, .stApp input, .stApp button {font-family:'Inter',sans-serif;}
h1, h2, h3 {font-family:'Playfair Display',serif !important; color:#F3E5B5 !important;}
header[data-testid="stHeader"] {background:transparent;}
section[data-testid="stSidebar"] {background:#080C17; border-right:1px solid rgba(212,175,55,.25);}
.hero {padding:34px 38px; border-radius:20px; margin-bottom:26px;
  background:linear-gradient(120deg, rgba(212,175,55,.16), rgba(18,26,46,.85) 55%);
  border:1px solid rgba(212,175,55,.35); box-shadow:0 18px 45px rgba(0,0,0,.4);}
.hero small {color:#D4AF37; letter-spacing:4px; font-weight:600;}
.hero h1 {margin:6px 0; padding:0; font-size:2.4rem;}
.hero p {margin:0; color:#B9C0D0;}
div[data-testid="stMetric"], div[data-testid="stForm"] {
  background:rgba(18,26,46,.75); border:1px solid rgba(212,175,55,.22);
  border-radius:16px; padding:18px 20px; box-shadow:0 8px 24px rgba(0,0,0,.28);}
div[data-testid="stMetricValue"] {color:#F3D77A; font-family:'Playfair Display',serif;}
div[data-testid="stForm"] {padding:26px;}
.stButton button, .stDownloadButton button, div[data-testid="stFormSubmitButton"] button {
  background:linear-gradient(135deg,#F3D77A,#B8902A) !important; border:0 !important;
  border-radius:10px; padding:.55rem 1.6rem; transition:.2s;}
.stButton button *, .stDownloadButton button *, div[data-testid="stFormSubmitButton"] button * {
  color:#0A0F1C !important; font-weight:600;}
.stButton button:hover, .stDownloadButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
  transform:translateY(-2px); box-shadow:0 8px 20px rgba(212,175,55,.35);}
.result {border-radius:16px; padding:24px 28px; margin:18px 0; background:#121A2E;
  border:1px solid var(--accent); border-left:7px solid var(--accent);}
.result span {color:#9AA3B8; font-size:.85rem;}
.result b {display:block; font-size:1.7rem; color:var(--accent); margin:4px 0;}
.bar {height:9px; border-radius:9px; background:#26304A; margin-top:12px; overflow:hidden;}
.bar i {display:block; height:100%; background:var(--accent);}
.block-container {max-width:860px; padding-top:2.5rem;}
.section {color:#D4AF37; font-weight:600; font-size:1rem; margin:10px 0 2px;
  padding-bottom:6px; border-bottom:1px solid rgba(212,175,55,.2);}
div[data-testid="stFormSubmitButton"] button {width:100%;}
section[data-testid="stSidebar"] .stButton button {width:100%; justify-content:flex-start;
  padding:.75rem 1rem; border-radius:12px; background:rgba(18,26,46,.7) !important;
  border:1px solid rgba(212,175,55,.18) !important;}
section[data-testid="stSidebar"] .stButton button * {color:#EDE9DF !important;}
section[data-testid="stSidebar"] .stButton button:hover {border-color:#D4AF37 !important;}
section[data-testid="stSidebar"] .stButton button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background:linear-gradient(135deg,#F3D77A,#B8902A) !important;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] *,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] * {color:#0A0F1C !important;}
.card {padding:22px 24px; border-radius:18px; margin:14px 0 8px;
  background:linear-gradient(150deg, rgba(212,175,55,.12), rgba(18,26,46,.9) 55%);
  border:1px solid rgba(212,175,55,.28); transition:border-color .12s;}
.card:hover {border-color:#F3D77A;}
.card .icon {font-size:2rem;}
.card b {display:block; color:#F3E5B5; font-size:1.15rem; margin:8px 0 4px;}
.card span {color:#B9C0D0; font-size:.95rem;}
.card ul {margin:12px 0 0; padding-inline-start:18px; color:#EDE9DF; font-size:.9rem;}
.card em {color:#D4AF37; font-style:normal; font-weight:600;}
</style>
"""

def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><small>BANKMIND AI</small><h1>{title}</h1>'
                f'<p>{subtitle}</p></div>', unsafe_allow_html=True)

def section(title: str):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)

def result_card(label: str, value: str, note: str, accent: str = "#D4AF37", percent=None):
    bar = "" if percent is None else f'<div class="bar"><i style="width:{percent}%"></i></div>'
    st.markdown(f'<div class="result" style="--accent:{accent}"><span>{escape(label)}</span>'
                f'<b>{escape(value)}</b><span>{escape(note)}</span>{bar}</div>',
                unsafe_allow_html=True)

@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)

def get_bundle(key: str):
    path = PATHS[key]
    # Also accept the file uploaded directly into models/ or next to app.py.
    options = [path, BASE_DIR / "models" / path.name, BASE_DIR / path.name]
    path = next((p for p in options if p.exists()), path)
    if not path.exists():
        st.error(f"Model file not found: {path}")
        st.stop()
    try:
        return load_bundle(str(path))
    except Exception as exc:
        st.error(f"Could not load {path.name}: {exc}")
        st.info("Make sure the installed library versions match the ones used for training.")
        st.stop()

# ---------------------------------------------------------------- Segmentation
SEGMENTATION_FEATURES = ["Recency", "Frequency", "Monetary", "AvgBalance"]


def _segmentation_range_warnings(X: pd.DataFrame, bundle: dict) -> list[str]:
    """Return warnings for values outside the model's observed training ranges."""
    ranges = bundle.get("training_ranges", {})
    warnings = []
    for column in SEGMENTATION_FEATURES:
        limits = ranges.get(column)
        if not isinstance(limits, dict) or "min" not in limits or "max" not in limits:
            continue
        low, high = float(limits["min"]), float(limits["max"])
        values = X[column].astype(float)
        outside = (values < low) | (values > high)
        if outside.any():
            warnings.append(
                f"{column}: observed training range was {low:,.2f} to {high:,.2f}; "
                f"{int(outside.sum())} input value(s) are outside that range. "
                "The model will still predict, but the result is an extrapolation."
            )
    return warnings


def segmentation_page():
    hero("Customer Segmentation", "Understand who your customers are from their banking behaviour.")
    bundle = get_bundle("segmentation")

    # Fail clearly if an old/incompatible artifact is still being loaded.
    features = bundle.get("features", [])
    labels = bundle.get("labels", {})
    pipeline = bundle.get("pipeline")
    if bundle.get("artifact_version") != 2:
        st.error(
            "The loaded segmentation model is an old artifact. Re-run the updated Customer Segmentation notebook "
            "to export artifact_version 2, then restart Streamlit."
        )
        st.stop()
    if features != SEGMENTATION_FEATURES:
        st.error(
            "The loaded segmentation model is incompatible with this app. "
            f"Expected features: {', '.join(SEGMENTATION_FEATURES)}. "
            f"Model features: {', '.join(map(str, features))}. "
            "Re-run the Customer Segmentation notebook and replace the saved model bundle."
        )
        st.stop()
    if pipeline is None or not isinstance(labels, dict):
        st.error("The segmentation model bundle is incomplete. Retrain and export the model from the notebook.")
        st.stop()

    single, batch = st.tabs(["Single customer", "Batch (CSV)"])

    with single:
        with st.form("segment_form"):
            section("Activity")
            c1, c2 = st.columns(2)
            recency = c1.number_input("Days since last transaction", min_value=1, value=55, step=1)
            frequency = c2.number_input("Number of transactions", min_value=1, value=1, step=1)
            section("Money")
            c1, c2 = st.columns(2)
            monetary = c1.number_input("Total spent", min_value=0.0, value=500.0, step=100.0)
            balance = c2.number_input("Average balance", min_value=0.0, value=17000.0, step=1000.0)
            submitted = st.form_submit_button("Predict segment", type="primary")
        if submitted:
            row = pd.DataFrame([{
                "Recency": recency,
                "Frequency": frequency,
                "Monetary": monetary,
                "AvgBalance": balance,
            }], columns=features, dtype=float)
            if not np.isfinite(row.to_numpy()).all():
                st.error("Please enter finite numeric values for all four features.")
            else:
                for message in _segmentation_range_warnings(row, bundle):
                    st.warning(message)
                cluster = int(pipeline.predict(row)[0])
                if cluster not in labels:
                    st.error(f"The model predicted Cluster {cluster}, but it has no saved business label.")
                else:
                    result_card("Customer segment", labels[cluster], "")

    with batch:
        st.caption(f"Required columns: {', '.join(features)}")
        file = st.file_uploader("Upload customers CSV", type="csv", key="seg_csv")
        if file is not None:
            try:
                data = pd.read_csv(file)
            except Exception as exc:
                st.error(f"Could not read the CSV file: {exc}")
                return
            missing = [c for c in features if c not in data.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
                return
            X = data[features].apply(pd.to_numeric, errors="coerce")
            finite = pd.Series(np.isfinite(X.to_numpy(dtype=float)).all(axis=1), index=X.index)
            integer_counts = (X["Recency"] % 1 == 0) & (X["Frequency"] % 1 == 0)
            non_negative = (X[["Monetary", "AvgBalance"]] >= 0).all(axis=1)
            positive_counts = (X[["Recency", "Frequency"]] >= 1).all(axis=1)
            valid = X.notna().all(axis=1) & finite & integer_counts & non_negative & positive_counts
            if not valid.any():
                st.error(
                    "No valid rows found. Recency and Frequency must be positive whole numbers; "
                    "Monetary and AvgBalance must be non-negative numeric values."
                )
                return
            if (~valid).any():
                st.warning(f"Skipped {int((~valid).sum())} invalid row(s). Check missing, non-numeric, infinite, or out-of-domain values.")
            valid_X = X.loc[valid, features].astype(float)
            for message in _segmentation_range_warnings(valid_X, bundle):
                st.warning(message)
            result = data.loc[valid].copy()
            predictions = pipeline.predict(valid_X)
            result["Cluster"] = predictions.astype(int)
            result["Segment"] = result["Cluster"].map(labels)
            unknown = result["Segment"].isna()
            if unknown.any():
                st.error(f"{int(unknown.sum())} prediction(s) have no saved segment label. Retrain and export the model bundle.")
                result = result.loc[~unknown].copy()
            if result.empty:
                return
            st.bar_chart(result["Segment"].value_counts(), color="#D4AF37")
            st.dataframe(result.head(1000), hide_index=True)
            st.download_button("Download results", result.to_csv(index=False).encode("utf-8"),
                               "segmented_customers.csv", "text/csv")

# ---------------------------------------------------------------- Fraud
TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def fraud_features(tx: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Feature engineering must stay identical to the PaySim training notebook."""
    df = tx.copy()
    if "hour_of_day" not in df.columns:
        df["hour_of_day"] = df["step"] % 24
    df["errorBalanceOrig"] = (
        df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    )
    df["errorBalanceDest"] = (
        df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    )
    df["orig_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1.0)
    df["is_account_emptied"] = (
        (df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)
    ).astype(int)
    return df[feature_cols]


def simulate_balances(tx_type: str, amount: float, old_org: float, old_dest: float):
    """Balances after a *normal* PaySim-style transaction.

    PaySim customers receive money in CASH_OUT / TRANSFER / DEBIT, cash-in lowers the
    agent's balance, and PAYMENT receivers are merchants whose balances are always 0.
    Using the same rule for every type (as before) produced inputs the model never saw.
    """
    if tx_type == "CASH_IN":
        return old_org + amount, max(0.0, old_dest - amount)
    if tx_type == "PAYMENT":
        return max(0.0, old_org - amount), 0.0
    return max(0.0, old_org - amount), old_dest + amount


def correct_fraud_prior(prob, bundle: dict):
    """Undo the probability shift introduced by training-only undersampling."""
    p = np.clip(np.asarray(prob, dtype=float), 1e-7, 1 - 1e-7)
    source_prior = float(bundle["sampled_prior"])
    target_prior = float(bundle["population_prior"])
    source_odds = p / (1.0 - p)
    prior_factor = (
        target_prior / (1.0 - target_prior)
    ) / (
        source_prior / (1.0 - source_prior)
    )
    adjusted_odds = source_odds * prior_factor
    return adjusted_odds / (1.0 + adjusted_odds)


def risk_score(prob: float, threshold: float) -> int:
    """0-100 score where the decision threshold is exactly 50."""
    threshold = min(max(threshold, 1e-9), 1 - 1e-9)
    if prob < threshold:
        return int(round(50 * prob / threshold))
    return int(round(50 + 50 * (prob - threshold) / (1 - threshold)))


def risk_decision(prob: float, threshold: float):
    score = risk_score(prob, threshold)
    if prob >= threshold:
        return score, "High Risk", "Hold for manual review / step-up verification"
    if prob >= threshold * 0.5:
        return score, "Medium Risk", "Additional verification (OTP / call)"
    return score, "Low Risk", "Approve subject to bank policy"


LARGE_AMOUNT = 500_000.0      # unusually large for CASH_IN / PAYMENT / DEBIT
NIGHT_HOURS = range(0, 6)     # 00:00-05:59
SAFE_TYPES = ("CASH_IN", "PAYMENT", "DEBIT")   # PaySim has zero fraud in these types


def rule_flags(tx_type: str, amount: float, old_org: float, hour: int) -> list:
    """Transparent safety rules that can only RAISE the risk level, never lower it.

    - TRANSFER / CASH_OUT: taking >= 90% of the sender's balance is flagged (the model
      is brittle there because PaySim fraud always empties the account to exactly 0).
    - CASH_IN / PAYMENT / DEBIT: PaySim contains no fraud in these types, so the model
      always says Low. Three independent signals are counted instead; one signal gives
      Medium, two or more give High.
    """
    flags = []
    drains = old_org > 0 and amount / old_org >= 0.9
    if tx_type in ("TRANSFER", "CASH_OUT"):
        if drains:
            flags.append("takes >=90% of the sender's balance")
    elif tx_type in SAFE_TYPES:
        if drains and tx_type in ("PAYMENT", "DEBIT"):
            flags.append("takes >=90% of the sender's balance")
        if amount >= LARGE_AMOUNT:
            flags.append(f"amount >= {LARGE_AMOUNT:,.0f}")
        if hour in NIGHT_HOURS:
            flags.append("night-time transaction (00-05h)")
    return flags


def apply_rules(level: str, score: int, tx_type: str, flags: list):
    """Raise (never lower) level/score according to the triggered rules."""
    if not flags or level == "High Risk":
        return level, score, ""
    if tx_type in SAFE_TYPES and len(flags) >= 2:
        return "High Risk", max(score, 75), " | Rules: " + "; ".join(flags)
    if level == "Low Risk":
        # night time alone is too weak to raise a risk level
        if tx_type in SAFE_TYPES and flags == ["night-time transaction (00-05h)"]:
            return level, score, ""
        return "Medium Risk", max(score, 25), " | Rule: " + "; ".join(flags)
    return level, score, " | Rules: " + "; ".join(flags)


def fraud_page():
    hero(
        "Fraud Detection Center",
        "Check whether a transaction looks suspicious."
    )
    bundle = get_bundle("fraud")
    if bundle.get("artifact_version") != 3:
        st.error(
            "This is an old fraud model bundle. Run all cells in the updated "
            "Fraud Detection notebook and replace models/fraud/fraud_detection_bundle.joblib."
        )
        st.stop()

    threshold = float(bundle["decision_threshold"])
    with st.container():
        st.session_state.setdefault("ft_amount", 5000.0)
        with st.form("fraud_form"):
            section("Transaction")
            c1, c2, c3 = st.columns(3)
            tx_type = c1.selectbox("Type", TX_TYPES, index=TX_TYPES.index("TRANSFER"))
            amount = c2.number_input("Amount", min_value=0.0, step=1000.0, key="ft_amount")
            hour = c3.number_input("Hour (0-23)", min_value=0, max_value=23, value=14, step=1)
            section("Balances")
            c1, c2 = st.columns(2)
            old_org = c1.number_input("Sender balance before", min_value=0.0, value=100000.0, step=1000.0)
            old_dest = c2.number_input("Receiver balance before", min_value=0.0, value=20000.0, step=1000.0)
            static_dest = st.checkbox("Receiver balance did not change")
            submitted = st.form_submit_button("Analyze", type="primary")

        if submitted:
            new_org, new_dest = simulate_balances(tx_type, amount, old_org, old_dest)
            if tx_type == "PAYMENT":
                old_dest = new_dest = 0.0  # merchants never carry a balance in PaySim
            elif static_dest:
                new_dest = old_dest
            tx = pd.DataFrame([{
                "type": tx_type,
                "amount": amount,
                "oldbalanceOrg": old_org,
                "newbalanceOrig": new_org,
                "oldbalanceDest": old_dest,
                "newbalanceDest": new_dest,
                "hour_of_day": int(hour),
            }])
            try:
                X_input = fraud_features(tx, bundle["feature_cols"])
                raw_prob = float(bundle["pipeline"].predict_proba(X_input)[0, 1])
                prob = float(correct_fraud_prior([raw_prob], bundle)[0])
                score, level, action = risk_decision(prob, threshold)
                flags = rule_flags(tx_type, amount, old_org, int(hour))
                new_level, score, rule_note = apply_rules(level, score, tx_type, flags)
                if new_level != level:
                    level = new_level
                    action = ("Hold for manual review / step-up verification" if level == "High Risk"
                              else "Additional verification (OTP / call)")
                color = {
                    "High Risk": "#FF5C6C",
                    "Medium Risk": "#F5B041",
                    "Low Risk": "#3DDC97",
                }[level]
                result_card(f"Fraud probability: {prob:.2%}", level, action, color, score)
            except Exception as exc:
                st.error(f"Could not score this transaction: {exc}")


# ---------------------------------------------------------------- Shared helpers
def require_keys(bundle, keys: list):
    missing = [k for k in keys if not isinstance(bundle, dict) or k not in bundle]
    if missing:
        st.error(f"Model bundle is incomplete, missing: {', '.join(missing)}. Re-run its notebook.")
        st.stop()


def show_risk(title: str, prob: float, threshold: float, high: str, low: str):
    flagged = prob >= threshold
    result_card(
        f"{title}: {prob:.2%}",
        high if flagged else low,
        "",
        "#FF5C6C" if flagged else "#3DDC97",
        round(prob * 100),
    )


def batch_scoring(key: str, required: list, predict, threshold: float, optional_blank=()):
    """Score an uploaded CSV. `predict` takes a numeric/categorical frame and returns probabilities."""
    st.caption(f"Required columns: {', '.join(required)}")
    file = st.file_uploader("Upload CSV", type="csv", key=f"{key}_csv")
    if file is None:
        return
    try:
        data = pd.read_csv(file)
        missing = [c for c in required if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
            return
        X = data[required].copy()
        for col in required:
            if col not in ("Geography", "Gender"):
                X[col] = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = X.drop(columns=list(optional_blank)).notna().all(axis=1)
        if "Geography" in required:
            valid &= X["Geography"].isin(GEOGRAPHIES) & X["Gender"].isin(GENDERS)
        if (~valid).any():
            st.warning(f"Skipped {int((~valid).sum())} invalid row(s).")
        if not valid.any():
            st.error("No valid rows found.")
            return
        result = data.loc[valid].copy()
        probs = np.asarray(predict(X.loc[valid]), dtype=float)
        result["Probability"] = probs.round(4)
        result["Flagged"] = (probs >= threshold).astype(int)
        c1, c2 = st.columns(2)
        c1.metric("Scored rows", f"{len(result):,}")
        c2.metric("Flagged", f"{int(result['Flagged'].sum()):,}")
        st.dataframe(result.head(1000), hide_index=True)
        st.download_button("Download results", result.to_csv(index=False).encode("utf-8"),
                           f"{key}_results.csv", "text/csv", key=f"{key}_download")
    except Exception as exc:
        st.error(f"Could not score the file: {exc}")


def score_single(row: dict, predict, threshold: float, title: str, high: str, low: str):
    try:
        prob = float(predict(pd.DataFrame([row]))[0])
        show_risk(title, prob, threshold, high, low)
    except Exception as exc:
        st.error(f"Could not score this customer: {exc}")


# ---------------------------------------------------------------- Credit Scoring
PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]


def credit_predict(raw: pd.DataFrame, bundle: dict):
    """Same steps as the Credit Scoring notebook: recode, clip, scale, predict."""
    X = raw[bundle["features"]].astype(float)
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    cols = bundle["amt_cols"]
    X[cols] = X[cols].clip(lower=bundle["low_bounds"], upper=bundle["high_bounds"], axis=1)
    scaled = pd.DataFrame(bundle["scaler"].transform(X), columns=X.columns, index=X.index)
    return bundle["model"].predict_proba(scaled)[:, 1]


PAY_STATUS = {-2: "No card use", -1: "Paid in full", 0: "Paid part of it",
              1: "1 month late", **{n: f"{n} months late" for n in range(2, 9)}}


def credit_page():
    hero("Credit Scoring", "Risk that a credit card customer defaults on the next payment.")
    bundle = get_bundle("credit")
    require_keys(bundle, ["model", "scaler", "amt_cols", "low_bounds", "high_bounds", "features", "threshold"])
    threshold = float(bundle["threshold"])
    predict = lambda X: credit_predict(X, bundle)
    single, batch = st.tabs(["Single customer", "Batch (CSV)"])

    with single:
        with st.form("credit_form"):
            section("Customer")
            c1, c2, c3 = st.columns(3)
            row = {
                "LIMIT_BAL": c1.number_input("Credit limit", min_value=0, value=140000, step=10000),
                "AGE": c2.number_input("Age", min_value=18, max_value=100, value=34),
                "SEX": c3.selectbox("Sex", [1, 2], format_func={1: "Male", 2: "Female"}.get),
                "EDUCATION": c1.selectbox("Education", [1, 2, 3, 4], index=1, format_func={
                    1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}.get),
                "MARRIAGE": c2.selectbox("Marital status", [1, 2, 3], index=1, format_func={
                    1: "Married", 2: "Single", 3: "Other"}.get),
            }
            section("Last 6 months")
            st.caption("Fill each month using the tabs below.")
            statuses, bills, payments = [], [], []
            names = ["Last month"] + [f"{n} months ago" for n in range(2, 7)]
            for i, tab in enumerate(st.tabs(names)):
                with tab:
                    statuses.append(st.selectbox("Did the customer pay?", list(PAY_STATUS), index=2,
                                                 format_func=PAY_STATUS.get, key=f"status_{i}"))
                    c1, c2 = st.columns(2)
                    bills.append(c1.number_input("Bill amount", value=20000, step=1000, key=f"bill_{i}"))
                    payments.append(c2.number_input("Amount paid", min_value=0, value=2000, step=500,
                                                    key=f"paid_{i}"))
            submitted = st.form_submit_button("Score customer", type="primary")
        if submitted:
            row.update(zip(PAY_COLS, statuses))
            row.update(zip(BILL_COLS, bills))
            row.update(zip(PAID_COLS, payments))
            score_single(row, predict, threshold, "Default score", "High Risk", "Low Risk")

    with batch:
        batch_scoring("credit", list(bundle["features"]), predict, threshold)


# ---------------------------------------------------------------- Churn
GEOGRAPHIES = ["France", "Germany", "Spain"]
GENDERS = ["Female", "Male"]
CHURN_INPUTS = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]


def churn_predict(raw: pd.DataFrame, bundle: dict):
    """One-hot encode explicitly: get_dummies(drop_first=True) on one row would drop everything."""
    X = raw.copy()
    X["Geography_Germany"] = (X["Geography"] == "Germany").astype(int)
    X["Geography_Spain"] = (X["Geography"] == "Spain").astype(int)
    X["Gender_Male"] = (X["Gender"] == "Male").astype(int)
    return bundle["model"].predict_proba(X[bundle["features"]])[:, 1]


def churn_page():
    hero("Customer Churn Prediction", "Spot customers who are likely to leave the bank.")
    bundle = get_bundle("churn")
    require_keys(bundle, ["model", "features", "threshold"])
    threshold = float(bundle["threshold"])
    predict = lambda X: churn_predict(X, bundle)
    single, batch = st.tabs(["Single customer", "Batch (CSV)"])
    yes_no = {0: "No", 1: "Yes"}.get

    with single:
        with st.form("churn_form"):
            section("Personal")
            c1, c2, c3 = st.columns(3)
            row = {
                "Age": c1.number_input("Age", min_value=18, max_value=100, value=38),
                "Gender": c2.selectbox("Gender", GENDERS),
                "Geography": c3.selectbox("Country", GEOGRAPHIES),
            }
            section("Account")
            c1, c2 = st.columns(2)
            row.update({
                "CreditScore": c1.number_input("Credit score", min_value=300, max_value=900, value=650),
                "Tenure": c2.number_input("Years with the bank", min_value=0, max_value=10, value=5),
                "Balance": c1.number_input("Balance", min_value=0.0, value=50000.0, step=1000.0),
                "EstimatedSalary": c2.number_input("Estimated salary", min_value=0.0, value=100000.0, step=1000.0),
                "NumOfProducts": c1.number_input("Number of products", min_value=1, max_value=4, value=2),
            })
            c1, c2 = st.columns(2)
            row["HasCrCard"] = c1.selectbox("Has credit card", [0, 1], index=1, format_func=yes_no)
            row["IsActiveMember"] = c2.selectbox("Active member", [0, 1], index=1, format_func=yes_no)
            submitted = st.form_submit_button("Predict churn", type="primary")
        if submitted:
            score_single(row, predict, threshold, "Churn score", "Likely to leave", "Likely to stay")

    with batch:
        batch_scoring("churn", CHURN_INPUTS, predict, threshold)


# ---------------------------------------------------------------- Loan Default
DELAY_COLS = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
              "NumberOfTimes90DaysLate"]
LOAN_INPUTS = ["RevolvingUtilizationOfUnsecuredLines", "age", "DebtRatio", "MonthlyIncome",
               "NumberOfOpenCreditLinesAndLoans", "NumberRealEstateLoansOrLines",
               "NumberOfDependents"] + DELAY_COLS
# The notebook does not save its imputation medians; these are fallbacks for blank values.
LOAN_INCOME_MEDIAN = 5400.0
LOAN_DEPENDENTS_MEDIAN = 0.0


def loan_predict(raw: pd.DataFrame, bundle: dict):
    """Same cleaning and feature engineering as the Loan Default notebook."""
    X = raw.copy()
    X["Income_Missing"] = X["MonthlyIncome"].isna().astype(int)
    X["MonthlyIncome"] = X["MonthlyIncome"].fillna(LOAN_INCOME_MEDIAN)
    X["NumberOfDependents"] = X["NumberOfDependents"].fillna(LOAN_DEPENDENTS_MEDIAN)
    X[DELAY_COLS] = X[DELAY_COLS].replace([96, 98], 0)
    X["age"] = X["age"].clip(lower=18, upper=100)
    X["RevolvingUtilizationOfUnsecuredLines"] = X["RevolvingUtilizationOfUnsecuredLines"].clip(upper=2.0)
    X["DebtRatio"] = X["DebtRatio"].clip(upper=5.0)
    X["Total_Delays"] = X[DELAY_COLS].sum(axis=1)
    return bundle["model"].predict_proba(X[bundle["features"]].astype(float))[:, 1]


def loan_page():
    hero("Loan Default Prediction", "Risk of serious delinquency within two years.")
    bundle = get_bundle("loan")
    require_keys(bundle, ["model", "features", "threshold"])
    threshold = float(bundle["threshold"])
    predict = lambda X: loan_predict(X, bundle)
    single, batch = st.tabs(["Single applicant", "Batch (CSV)"])

    with single:
        with st.form("loan_form"):
            section("Applicant")
            c1, c2, c3 = st.columns(3)
            row = {
                "age": c1.number_input("Age", min_value=18, max_value=100, value=38),
                "MonthlyIncome": c2.number_input("Monthly income", min_value=0.0, value=5000.0, step=500.0),
                "NumberOfDependents": c3.number_input("Dependents", min_value=0, value=1),
            }
            section("Debts and credit")
            c1, c2 = st.columns(2)
            row.update({
                "RevolvingUtilizationOfUnsecuredLines": c1.number_input(
                    "Credit utilization (0.35 = 35%)", min_value=0.0, max_value=2.0, value=0.35, step=0.05),
                "DebtRatio": c2.number_input("Debt ratio", min_value=0.0, max_value=5.0, value=0.40, step=0.05),
                "NumberOfOpenCreditLinesAndLoans": c1.number_input("Open credit lines and loans", min_value=0, value=6),
                "NumberRealEstateLoansOrLines": c2.number_input("Real estate loans", min_value=0, value=1),
            })
            section("Late payments (number of times)")
            c1, c2, c3 = st.columns(3)
            for col, box, label in zip(DELAY_COLS, (c1, c2, c3), ("30-59 days", "60-89 days", "90+ days")):
                row[col] = box.number_input(label, min_value=0, max_value=20, value=0)
            submitted = st.form_submit_button("Assess risk", type="primary")
        if submitted:
            score_single(row, predict, threshold, "Default score", "High Risk", "Low Risk")

    with batch:
        batch_scoring("loan", LOAN_INPUTS, predict, threshold,
                      optional_blank=("MonthlyIncome", "NumberOfDependents"))


# ---------------------------------------------------------------- Home and navigation
MODULES = {
    "Customer Segmentation": ("👥", "Discover which group each customer belongs to.", segmentation_page),
    "Fraud Detection": ("🛡️", "Check whether a transaction looks suspicious.", fraud_page),
    "Credit Scoring": ("💳", "Estimate card payment default risk.", credit_page),
    "Customer Churn": ("🔄", "Spot customers who may leave the bank.", churn_page),
    "Loan Default": ("🏦", "Assess two-year delinquency risk.", loan_page),
}


def go_to(page: str):
    st.session_state["page"] = page


def home_page():
    hero("Welcome to BankMind AI", "Smart tools that help a bank understand its customers and spot risk.")
    columns = st.columns(2)
    for i, (name, (icon, text, _)) in enumerate(MODULES.items()):
        with columns[i % 2]:
            st.markdown(f'<div class="card"><div class="icon">{icon}</div><b>{name}</b>'
                        f'<span>{text}</span></div>', unsafe_allow_html=True)
            st.button(f"Open {name}", key=f"open_{i}", on_click=go_to, args=(name,),
                      use_container_width=True)


# name: (what it does, example, what you enter, what you get)
ABOUT_AR = {
    "Customer Segmentation": (
        "بتقسم العملاء لمجموعات حسب تعاملهم مع البنك، عشان كل مجموعة يتقدملها العرض المناسب.",
        "عميل بيستخدم حسابه كتير وبيصرف مبالغ كبيرة غير عميل نادراً ما بيستخدمه.",
        "آخر مرة استخدم حسابه من كام يوم، وعمل كام معاملة، وصرف كام، ومتوسط رصيده.",
        "اسم المجموعة اللي العميل تبعها."),
    "Fraud Detection": (
        "بتفحص العملية البنكية وتقول هل شكلها مريب.",
        "تحويل كل رصيد الحساب مرة واحدة الساعة 3 الفجر.",
        "نوع العملية، والمبلغ، والساعة، ورصيد المرسل والمستلم.",
        "درجة الخطر: قليلة أو متوسطة أو عالية."),
    "Credit Scoring": (
        "بتتوقع هل صاحب الكارت الائتماني ممكن ميقدرش يسدد الدفعة الجاية.",
        "عميل متأخر في السداد بقاله كذا شهر.",
        "بيانات العميل، ولازم تدخل آخر 6 شهور كلهم: دفع ولا لاء، وقيمة الفاتورة، والمبلغ المدفوع.",
        "نسبة الخطر، وهل هي عالية ولا قليلة."),
    "Customer Churn": (
        "بتتوقع هل العميل ممكن يسيب البنك، عشان البنك يلحق يهتم بيه.",
        "عميل بطل يستخدم خدمات البنك.",
        "سنه وبلده، وبيانات حسابه ورصيده.",
        "هل غالباً هيكمل ولا هيمشي."),
    "Loan Default": (
        "بتتوقع هل اللي طالب قرض ممكن يتعثر جامد في السداد خلال سنتين.",
        "شخص عليه ديون كتير بالنسبة لدخله واتأخر قبل كده.",
        "السن، والدخل، والديون، وعدد مرات التأخير.",
        "نسبة الخطر، وهل هي عالية ولا قليلة."),
}
ABOUT_EN = {
    "Customer Segmentation": (
        "Groups customers by how they use the bank, so each group can get suitable offers.",
        "A frequent big spender differs from someone who rarely uses the account.",
        "Days since last use, number of transactions, amount spent and average balance.",
        "The group the customer belongs to."),
    "Fraud Detection": (
        "Checks whether a bank transaction looks suspicious.",
        "Moving the whole balance at once at 3 a.m.",
        "Transaction type, amount, hour, and both balances.",
        "Low, medium or high risk."),
    "Credit Scoring": (
        "Estimates whether a card holder may miss the next payment.",
        "A customer who has been paying late for months.",
        "Customer details, and you must fill in all of the last 6 months: payment status, bill and amount paid.",
        "A risk score, marked high or low."),
    "Customer Churn": (
        "Estimates whether a customer may leave the bank, so the bank can act early.",
        "A customer who stopped using the bank's services.",
        "Age, country, account details and balance.",
        "Likely to stay or likely to leave."),
    "Loan Default": (
        "Estimates whether a borrower may fall seriously behind within two years.",
        "High debts compared with income, and earlier late payments.",
        "Age, income, debts and number of late payments.",
        "A risk score, marked high or low."),
}


def about_page():
    hero("About the project", "What each tool does, in plain words.")
    english, arabic = st.tabs(["English", "بالعربي"])
    for tab, content, direction, labels, note in (
        (english, ABOUT_EN, "ltr", ("Example", "You enter", "You get"),
         "Educational project. Results are estimates, not banking decisions."),
        (arabic, ABOUT_AR, "rtl", ("مثال", "بتدخل", "بتاخد"),
         "المشروع تعليمي، والنتايج توقعات وليست قرارات بنكية."),
    ):
        with tab:
            for name, (what, example, inputs, output) in content.items():
                items = "".join(f"<li><em>{label}:</em> {value}</li>"
                                for label, value in zip(labels, (example, inputs, output)))
                st.markdown(f'<div class="card" dir="{direction}"><div class="icon">{MODULES[name][0]}</div>'
                            f'<b>{name}</b><span>{what}</span><ul>{items}</ul></div>',
                            unsafe_allow_html=True)
            st.caption(note)


PAGES = {"Home": home_page, "About": about_page, **{name: item[2] for name, item in MODULES.items()}}
ICONS = {"Home": "🏠", "About": "ℹ️", **{name: item[0] for name, item in MODULES.items()}}

st.markdown(STYLE, unsafe_allow_html=True)
for model_path in PATHS.values():
    for option in (model_path, BASE_DIR / "models" / model_path.name, BASE_DIR / model_path.name):
        if option.exists():
            try:
                load_bundle(str(option))
            except Exception:
                pass  # the module's own page reports the error
            break
st.sidebar.title("🏦 BankMind AI")
choice = st.session_state.get("page", "Home")
for name in PAGES:
    st.sidebar.button(f"{ICONS[name]}  {name}", key=f"nav_{name}", on_click=go_to, args=(name,),
                      type="primary" if name == choice else "secondary", use_container_width=True)
st.sidebar.caption("Educational project. Results are estimates, not banking decisions.")
PAGES[choice]()
