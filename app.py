
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from datetime import date

st.set_page_config(
    page_title="LoanGuard Local",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ASSETS_DIR = APP_DIR / "assets"

st.markdown("""
<style>
:root {
    --navy:#14213d;
    --blue:#2f6fed;
    --teal:#1dbb9b;
    --orange:#ffad33;
    --red:#ef5b67;
    --purple:#7957e8;
    --ink:#172033;
    --muted:#657089;
    --line:#e8edf5;
    --card:#ffffff;
    --bg:#f6f8fc;
}
.stApp { background: var(--bg); color: var(--ink); }
[data-testid="stSidebar"] { background: #ffffff; border-right:1px solid var(--line); }
.block-container { max-width: 1500px; padding-top: 1.2rem; }
h1,h2,h3,h4 { color: var(--ink) !important; }
.small-muted { color:var(--muted); font-size:.88rem; }
.hero {
    background: linear-gradient(135deg,#eaf2ff 0%,#eefbf7 55%,#fff5e9 100%);
    border:1px solid #dce6f4; border-radius:24px; padding:30px 32px; margin-bottom:20px;
}
.hero h1 { font-size: 2.15rem; margin:0 0 .35rem 0; }
.hero p { color:#55627a; font-size:1.03rem; margin:0; }
.pill {display:inline-block; padding:7px 12px; border-radius:999px; background:#fff;
      border:1px solid #dbe5f2; margin:8px 8px 0 0; font-size:.86rem; color:#36435c;}
.card {
    background:#fff; border:1px solid var(--line); border-radius:18px; padding:18px;
    box-shadow: 0 8px 24px rgba(22,43,77,.045);
}
.kpi-title { color:#69758c; font-size:.84rem; }
.kpi-value { color:var(--ink); font-size:1.85rem; font-weight:750; }
.risk-note { padding:14px 16px; border-radius:14px; border:1px solid #f2d6d9; background:#fff4f5; color:#7a2630;}
.info-note { padding:14px 16px; border-radius:14px; border:1px solid #dce8fb; background:#f4f8ff; color:#314e84;}
.footer-note { color:#68758d; font-size:.82rem; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:14px; border-radius:16px; }
</style>
""", unsafe_allow_html=True)

REQUIRED = [
    "loan_id","loan_type","loan_amount","annual_interest_rate","term_months",
    "origination_fee_pct","late_fee","prepayment_penalty","rollover_allowed",
    "estimated_monthly_payment","monthly_income","monthly_debt_payments",
    "hidden_fee_flag","apr_disclosed","payment_frequency","has_collateral",
    "review_date","source_type"
]

def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ","_") for c in df.columns]
    return df

def safe_bool(v):
    return str(v).strip().lower() in {"yes","true","1","y","t"}

def load_demo():
    return pd.read_csv(DATA_DIR/"sample_loan_terms.csv")

def clean_df(df):
    df = normalize_columns(df)
    for col in ["loan_amount","annual_interest_rate","term_months","origination_fee_pct","late_fee",
                "prepayment_penalty","estimated_monthly_payment","monthly_income","monthly_debt_payments"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "review_date" in df:
        df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    return df

def risk_row(r):
    score = 0.0
    factors = []
    # Interest rate pressure
    rate = float(r.get("annual_interest_rate", 0) or 0)
    if rate >= 35:
        score += 24; factors.append("Very high interest rate")
    elif rate >= 25:
        score += 18; factors.append("High interest rate")
    elif rate >= 15:
        score += 10; factors.append("Elevated interest rate")
    # Fees
    fee = float(r.get("origination_fee_pct", 0) or 0)
    if fee >= 8:
        score += 12; factors.append("High origination fee")
    elif fee >= 5:
        score += 8; factors.append("Elevated origination fee")
    late = float(r.get("late_fee", 0) or 0)
    if late >= 100:
        score += 8; factors.append("Large late fee")
    elif late >= 50:
        score += 5; factors.append("Meaningful late fee")
    # Prepayment
    pp = float(r.get("prepayment_penalty", 0) or 0)
    if pp > 0:
        score += 7; factors.append("Prepayment penalty")
    # Hidden/disclosure
    if safe_bool(r.get("hidden_fee_flag", False)):
        score += 16; factors.append("Potential hidden-fee flag")
    if not safe_bool(r.get("apr_disclosed", True)):
        score += 12; factors.append("APR not clearly disclosed")
    # Rollover
    if safe_bool(r.get("rollover_allowed", False)):
        score += 8; factors.append("Rollover feature increases repayment-pressure risk")
    # Affordability / DTI
    income = float(r.get("monthly_income", 0) or 0)
    debt = float(r.get("monthly_debt_payments", 0) or 0)
    payment = float(r.get("estimated_monthly_payment", 0) or 0)
    dti = ((debt + payment) / income * 100) if income > 0 else np.nan
    if not np.isnan(dti):
        if dti >= 60:
            score += 18; factors.append("Very high estimated debt-to-income burden")
        elif dti >= 45:
            score += 12; factors.append("High estimated debt-to-income burden")
        elif dti >= 35:
            score += 7; factors.append("Elevated estimated debt-to-income burden")
    # Frequency
    pf = str(r.get("payment_frequency","")).lower()
    if "weekly" in pf:
        score += 4; factors.append("Frequent payment cycle")
    # Limit to 100
    score = min(100, round(score,1))
    if score >= 70: band = "Critical Review"
    elif score >= 50: band = "High Review"
    elif score >= 30: band = "Review"
    else: band = "Monitor"
    return score, band, dti, factors

def score_df(df):
    out = df.copy()
    vals = out.apply(lambda r: risk_row(r), axis=1)
    out["risk_score"] = [v[0] for v in vals]
    out["classification"] = [v[1] for v in vals]
    out["estimated_dti_pct"] = [v[2] for v in vals]
    out["risk_factors"] = ["; ".join(v[3]) if v[3] else "No major rule-based red flags" for v in vals]
    return out

# Sidebar
st.sidebar.markdown("## 🛡️ LoanGuard Local")
st.sidebar.caption("Consumer loan-term risk screening")
uploaded = st.sidebar.file_uploader("Upload authorized loan CSV", type=["csv"])
use_demo = st.sidebar.toggle("Use included sample data", value=True)

if uploaded is not None:
    raw = pd.read_csv(uploaded)
elif use_demo:
    raw = load_demo()
else:
    raw = pd.DataFrame(columns=REQUIRED)

df = clean_df(raw)
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.stop()

scored = score_df(df)

st.sidebar.markdown("---")
min_score = st.sidebar.slider("Minimum risk score", 0, 100, 0)
bands = st.sidebar.multiselect("Classification", sorted(scored["classification"].unique()),
                               default=sorted(scored["classification"].unique()))
types = st.sidebar.multiselect("Loan type", sorted(scored["loan_type"].dropna().astype(str).unique()),
                               default=sorted(scored["loan_type"].dropna().astype(str).unique()))
view = scored[
    (scored["risk_score"] >= min_score) &
    (scored["classification"].isin(bands)) &
    (scored["loan_type"].astype(str).isin(types))
].copy()

st.markdown("""
<div class="hero">
  <div class="small-muted">CONSUMER FINANCE • TERMS • RISK • REVIEW</div>
  <h1>Loan terms, risk signals made visible.</h1>
  <p>Screen authorized loan records for potentially harmful term patterns using transparent, explainable rules — locally and without external APIs.</p>
  <span class="pill">💳 Interest & APR</span>
  <span class="pill">🧾 Fees & penalties</span>
  <span class="pill">📅 Repayment terms</span>
  <span class="pill">📉 Affordability pressure</span>
  <span class="pill">🔎 Disclosure checks</span>
  <span class="pill">📊 Explainable</span>
</div>
""", unsafe_allow_html=True)

high = int((scored["risk_score"] >= 70).sum())
medium = int(((scored["risk_score"] >= 40) & (scored["risk_score"] < 70)).sum())
low = int((scored["risk_score"] < 40).sum())
avg_score = float(scored["risk_score"].mean()) if len(scored) else 0
total_amount = float(scored["loan_amount"].sum()) if len(scored) else 0
avg_dti = float(scored["estimated_dti_pct"].dropna().mean()) if scored["estimated_dti_pct"].notna().any() else np.nan

k1,k2,k3,k4,k5 = st.columns(5)
with k1:
    st.markdown(f"<div class='card'><div class='kpi-title'>Loans screened</div><div class='kpi-value'>{len(scored):,}</div><div class='small-muted'>Local records</div></div>", unsafe_allow_html=True)
with k2:
    st.markdown(f"<div class='card'><div class='kpi-title'>High / critical reviews</div><div class='kpi-value'>{high:,}</div><div class='small-muted'>{(high/len(scored)*100 if len(scored) else 0):.1f}% of records</div></div>", unsafe_allow_html=True)
with k3:
    st.markdown(f"<div class='card'><div class='kpi-title'>Average risk score</div><div class='kpi-value'>{avg_score:.1f}<span style='font-size:.9rem'> / 100</span></div><div class='small-muted'>Rule-based</div></div>", unsafe_allow_html=True)
with k4:
    st.markdown(f"<div class='card'><div class='kpi-title'>Loan amount screened</div><div class='kpi-value'>${total_amount:,.0f}</div><div class='small-muted'>Authorized sample</div></div>", unsafe_allow_html=True)
with k5:
    dti_text = f"{avg_dti:.1f}%" if not np.isnan(avg_dti) else "—"
    st.markdown(f"<div class='card'><div class='kpi-title'>Avg estimated DTI</div><div class='kpi-value'>{dti_text}</div><div class='small-muted'>Context only</div></div>", unsafe_allow_html=True)

st.markdown("### Risk intelligence overview")
c1,c2,c3 = st.columns([1.05,1.05,0.9])
with c1:
    dist = pd.DataFrame({"Classification":["Critical Review","High Review","Review","Monitor"],
                         "Loans":[int((scored["classification"]=="Critical Review").sum()),
                                  int((scored["classification"]=="High Review").sum()),
                                  int((scored["classification"]=="Review").sum()),
                                  int((scored["classification"]=="Monitor").sum())]})
    fig = px.pie(dist, names="Classification", values="Loans", hole=.62, title="Risk classification distribution")
    fig.update_layout(margin=dict(l=0,r=0,t=45,b=0), paper_bgcolor="white", plot_bgcolor="white", legend_title=None)
    st.plotly_chart(fig, use_container_width=True)
with c2:
    trend = scored.copy()
    trend["review_date"] = pd.to_datetime(trend["review_date"], errors="coerce")
    trend = trend.dropna(subset=["review_date"]).groupby("review_date", as_index=False)["risk_score"].mean()
    fig = px.line(trend, x="review_date", y="risk_score", markers=True, title="Average risk trend")
    fig.update_yaxes(range=[0,100], title="Average score")
    fig.update_layout(margin=dict(l=0,r=0,t=45,b=0), paper_bgcolor="white", plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)
with c3:
    by_type = scored.groupby("loan_type", as_index=False)["risk_score"].mean().sort_values("risk_score", ascending=False)
    fig = px.bar(by_type, x="risk_score", y="loan_type", orientation="h", title="Risk by loan type", text_auto=".1f")
    fig.update_xaxes(range=[0,100])
    fig.update_layout(margin=dict(l=0,r=0,t=45,b=0), paper_bgcolor="white", plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("### Red-flag analytics")
r1,r2,r3 = st.columns(3)
with r1:
    fees = {
        "High interest rate": int((scored["annual_interest_rate"] >= 25).sum()),
        "Hidden fee flag": int(scored["hidden_fee_flag"].map(safe_bool).sum()),
        "No APR disclosure": int((~scored["apr_disclosed"].map(safe_bool)).sum()),
        "Prepayment penalty": int((scored["prepayment_penalty"] > 0).sum()),
        "Rollover allowed": int(scored["rollover_allowed"].map(safe_bool).sum()),
    }
    rf = pd.DataFrame({"Flag":list(fees.keys()),"Loans":list(fees.values())}).sort_values("Loans", ascending=True)
    fig = px.bar(rf, x="Loans", y="Flag", orientation="h", title="Top rule-based red flags", text_auto=True)
    fig.update_layout(margin=dict(l=0,r=0,t=45,b=0), paper_bgcolor="white", plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)
with r2:
    fig = px.scatter(scored, x="annual_interest_rate", y="risk_score", size="loan_amount",
                     color="classification", hover_name="loan_id",
                     title="Interest rate × risk score",
                     labels={"annual_interest_rate":"APR / annual interest rate (%)","risk_score":"Risk score"})
    fig.update_layout(margin=dict(l=0,r=0,t=45,b=0), paper_bgcolor="white", plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)
with r3:
    fig = px.scatter(scored, x="estimated_dti_pct", y="risk_score", size="loan_amount",
                     color="classification", hover_name="loan_id",
                     title="Affordability pressure × risk",
                     labels={"estimated_dti_pct":"Estimated DTI (%)","risk_score":"Risk score"})
    fig.update_layout(margin=dict(l=0,r=0,t=45,b=0), paper_bgcolor="white", plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("### Priority loan review")
display_cols = ["loan_id","loan_type","loan_amount","annual_interest_rate","origination_fee_pct",
                "prepayment_penalty","estimated_monthly_payment","estimated_dti_pct",
                "risk_score","classification","risk_factors"]
st.dataframe(view[display_cols].sort_values("risk_score", ascending=False),
             use_container_width=True, hide_index=True)

csv_bytes = view.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Export scored review CSV", data=csv_bytes,
                   file_name="scored_loan_risk_review.csv", mime="text/csv")

st.markdown("### Consumer review guidance")
st.markdown("""
<div class="info-note">
<strong>Use this as a screening aid, not a decision engine.</strong>
Potential red flags should be verified against the actual loan agreement, applicable disclosures,
and the consumer's circumstances. The tool does not determine whether a lender or loan is illegal,
predatory, suitable, affordable, or compliant with any law.
</div>
""", unsafe_allow_html=True)

st.markdown("---")
st.markdown("<div class='footer-note'>100% local CSV processing • No external APIs • Explainable rules • Human review required • Do not upload unnecessary personal identifiers</div>", unsafe_allow_html=True)
