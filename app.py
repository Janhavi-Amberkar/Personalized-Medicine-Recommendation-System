"""
MediMatch AI - Personalized Medicine Recommendation System
Streamlit web app: login with roles, disease prediction, medicine recommendation,
analytics dashboard, model performance and downloadable PDF report.

Run locally:  streamlit run app.py
"""
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from nltk.stem.porter import PorterStemmer
from sklearn.metrics.pairwise import cosine_similarity

from utils import auth
from utils.pdf_report import build_pdf

BASE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="MediMatch AI | Medicine Recommendation", page_icon="🩺", layout="wide",
                   initial_sidebar_state="expanded")

PALETTE = ["#4f46e5", "#0d9488", "#f59e0b", "#ec4899", "#0ea5e9", "#8b5cf6", "#22c55e", "#ef4444"]
RISK_STYLE = {"Low": ("#16a34a", "#dcfce7"), "Moderate": ("#b45309", "#fef3c7"), "High": ("#dc2626", "#fee2e2"),
              "Emergency": ("#ffffff", "#dc2626")}

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1b4b 0%, #312e81 55%, #134e4a 100%); }
[data-testid="stSidebar"] * { color: #e0e7ff !important; }
[data-testid="stSidebar"] .stRadio label { padding: 6px 4px; border-radius: 8px; }
.hero { background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 45%, #0d9488 100%); color: white; padding: 30px 34px;
        border-radius: 20px; margin-bottom: 22px; box-shadow: 0 12px 30px rgba(79,70,229,.25); }
.hero h1 { color: white; font-size: 2.1rem; font-weight: 800; margin: 0 0 6px 0; }
.hero p { color: #e0e7ff; font-size: 1.02rem; margin: 0; }
.card { background: var(--secondary-background-color); border: 1px solid rgba(100,116,139,.18); border-radius: 16px;
        padding: 18px 20px; height: 100%; box-shadow: 0 4px 14px rgba(15,23,42,.05); }
.card h4 { margin: 0 0 6px 0; font-size: 1.02rem; }
.card p { margin: 0; color: #64748b; font-size: .92rem; }
.kpi { border-radius: 16px; padding: 16px 18px; color: white; box-shadow: 0 8px 20px rgba(15,23,42,.12); }
.kpi .v { font-size: 1.75rem; font-weight: 800; line-height: 1.1; }
.kpi .l { font-size: .82rem; opacity: .9; text-transform: uppercase; letter-spacing: .04em; }
.result { border-radius: 18px; padding: 22px 24px; background: linear-gradient(135deg, #eef2ff 0%, #f0fdfa 100%);
          border: 1px solid #c7d2fe; color: #1e1b4b; }
.result h2 { margin: 0; color: #3730a3; font-weight: 800; }
.badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600; margin: 4px 6px 0 0; }
.pill { display: inline-block; padding: 6px 12px; margin: 4px; border-radius: 10px; background: #eef2ff; color: #3730a3;
        font-weight: 500; font-size: .9rem; border: 1px solid #c7d2fe; }
.disclaimer { background: #fff7ed; border-left: 5px solid #f97316; color: #7c2d12; padding: 12px 16px; border-radius: 10px;
              font-size: .88rem; margin-top: 10px; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #4f46e5, #0d9488); color: white; border: 0; border-radius: 10px; font-weight: 600;
    padding: .55rem 1.2rem; }
div.stButton > button:hover, div.stDownloadButton > button:hover, div.stFormSubmitButton > button:hover { filter: brightness(1.08); color: white; }
</style>
""", unsafe_allow_html=True)

DISCLAIMER = ("⚠️ <b>Medical disclaimer:</b> MediMatch AI is an educational machine learning project. "
              "It does not give a medical diagnosis or prescription. Always consult a qualified doctor before taking any medicine. "
              "In an emergency call your local emergency number (108 / 112 in India).")


# ------------------------------------------------------------------ load models and data
@st.cache_resource(show_spinner="Loading models…")
def load_assets():
    m = os.path.join(BASE, "models")
    model = pickle.load(open(os.path.join(m, "best_model.pkl"), "rb"))
    encoder = pickle.load(open(os.path.join(m, "encoder.pkl"), "rb"))
    db = pickle.load(open(os.path.join(m, "medicine_db.pkl"), "rb"))
    rec = pickle.load(open(os.path.join(m, "recommender.pkl"), "rb"))
    return model, encoder, db, rec


@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE, "data", "processed", "medical_dataset_enriched.csv"))
    comp = pd.read_csv(os.path.join(BASE, "reports", "model_comparison.csv"))
    return df, comp


model, encoder, DB, REC = load_assets()
DATA, COMPARISON = load_data()
SYMPTOMS = DB["symptoms"]
WEIGHTS = DB["severity_weights"]
CATALOG = REC["catalog"]
ps = PorterStemmer()


def pretty(s: str) -> str:
    return s.replace("_", " ").strip().capitalize()


def age_group(age: int) -> str:
    return "Child" if age <= 12 else "Young Adult" if age <= 25 else "Adult" if age <= 59 else "Senior"


def predict(symptoms, top_k=3):
    vec = pd.DataFrame([[1 if s in symptoms else 0 for s in SYMPTOMS]], columns=SYMPTOMS)
    proba = model.predict_proba(vec)[0]
    idx = proba.argsort()[::-1][:top_k]
    return [(encoder.classes_[i], float(proba[i])) for i in idx]


def similar_medicines(name, n=5):
    hits = CATALOG.index[CATALOG["Medicine"] == name]
    if len(hits) == 0:
        return pd.DataFrame()
    i = hits[0]
    scores = sorted(enumerate(REC["similarity"][i]), key=lambda x: x[1], reverse=True)
    rows = [(CATALOG.iloc[j].Medicine, CATALOG.iloc[j].Used_For, float(s)) for j, s in scores if j != i][:n]
    return pd.DataFrame(rows, columns=["Medicine", "Used for", "Similarity"])


def text_search(query, n=8):
    q = REC["vectorizer"].transform([" ".join(ps.stem(w) for w in query.lower().split())])
    sims = cosine_similarity(q, REC["vectorizer"].transform(CATALOG["tags"])).ravel()
    top = sims.argsort()[::-1][:n]
    out = CATALOG.iloc[top][["Medicine", "Used_For", "Source"]].copy()
    out["Match"] = sims[top]
    return out[out["Match"] > 0]


def risk_level(urgency, severity_score, age, duration):
    if urgency == "Emergency":
        return "Emergency"
    points = (2 if urgency == "Soon" else 0) + (2 if severity_score > 30 else 1 if severity_score > 15 else 0)
    points += 1 if (age <= 5 or age >= 65) else 0
    points += 1 if duration >= 7 else 0
    return "High" if points >= 4 else "Moderate" if points >= 2 else "Low"


def personal_notes(age, gender, pregnant, duration, allergies, meds, urgency, contagious):
    notes = []
    if age <= 12:
        notes.append("Child patient: medicine doses must be weight-based. Please see a paediatrician.")
    elif age >= 60:
        notes.append("Senior patient: check for drug interactions and kidney/liver function before new medicines.")
    if gender == "Female" and pregnant:
        notes.append("Pregnancy: many medicines are unsafe in pregnancy. Do not self-medicate; consult your gynaecologist.")
    if duration >= 7:
        notes.append(f"Symptoms for {duration} days: a doctor visit is recommended, as long-lasting symptoms need a check-up.")
    if allergies:
        hits = [m for m in meds for a in allergies if a and a in m.lower()]
        if hits:
            notes.append(f"Allergy alert: you listed an allergy that matches {', '.join(sorted(set(hits)))}. Avoid it.")
        notes.append(f"Known allergies: {', '.join(allergies)}. Tell your doctor before any prescription.")
    if contagious == "Yes":
        notes.append("This condition can spread to others: wash hands often, and limit close contact until you recover.")
    if urgency == "Emergency":
        notes.append("EMERGENCY: seek medical care immediately.")
    return notes


def kpi(col, value, label, color):
    col.markdown(f"<div class='kpi' style='background:{color}'><div class='v'>{value}</div><div class='l'>{label}</div></div>",
                 unsafe_allow_html=True)


def style_fig(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), font=dict(family="Inter"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
    return fig


# ------------------------------------------------------------------ login page
def login_page():
    st.markdown("<div class='hero'><h1>🩺 MediMatch AI</h1><p>Personalized disease prediction and medicine recommendation, "
                "powered by machine learning and NLP.</p></div>", unsafe_allow_html=True)
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        for col, (t, d) in zip([c1, c2, c1, c2], [
            ("🧠 Smart prediction", "RandomForest model trained on 41 diseases and 132 symptoms."),
            ("💊 Medicine matching", "NLP cosine similarity across 1,100+ medicines."),
            ("🎯 Personalised", "Advice adapts to age, gender, pregnancy, allergies and duration."),
            ("📊 Analytics & reports", "Interactive dashboard and one-click PDF health report.")]):
            col.markdown(f"<div class='card' style='margin-bottom:14px'><h4>{t}</h4><p>{d}</p></div>", unsafe_allow_html=True)
        st.info("**Demo accounts**  \n👤 User: `demo` / `demo123`  \n📈 Analyst: `analyst` / `analyst123`  \n🛡️ Admin: `admin` / `admin123`")
    with right:
        tab_in, tab_up = st.tabs(["🔐 Login", "📝 Sign up"])
        with tab_in:
            with st.form("login"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                if st.form_submit_button("Login", width="stretch"):
                    user = auth.login(u, p)
                    if user:
                        st.session_state.user = user
                        st.session_state.history = []
                        auth.log_activity(user, "login")
                        st.rerun()
                    else:
                        st.error("Wrong username or password.")
        with tab_up:
            with st.form("signup"):
                n = st.text_input("Full name")
                u2 = st.text_input("Choose a username")
                p2 = st.text_input("Choose a password", type="password")
                if st.form_submit_button("Create account", width="stretch"):
                    ok, msg = auth.signup(u2, p2, n)
                    (st.success if ok else st.error)(msg)
    st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ pages
def page_home(user):
    st.markdown(f"<div class='hero'><h1>Welcome, {user['name']} 👋</h1><p>Tell us your symptoms and get a likely condition, "
                "matching medicines, precautions, diet and lifestyle tips, all in one place.</p></div>", unsafe_allow_html=True)
    c = st.columns(4)
    kpi(c[0], DATA["prognosis"].nunique(), "Diseases covered", "linear-gradient(135deg,#4f46e5,#7c3aed)")
    kpi(c[1], len(SYMPTOMS), "Symptoms understood", "linear-gradient(135deg,#0d9488,#14b8a6)")
    kpi(c[2], f"{len(CATALOG):,}", "Medicines indexed", "linear-gradient(135deg,#f59e0b,#f97316)")
    kpi(c[3], f"{COMPARISON.iloc[0]['Accuracy']:.0%}", f"{DB['best_model_name']} accuracy", "linear-gradient(135deg,#ec4899,#db2777)")
    st.write("")
    st.subheader("How it works")
    steps = [("1️⃣ Enter symptoms", "Pick your symptoms plus age, gender and other details."),
             ("2️⃣ AI prediction", "The model ranks the 3 most likely conditions with confidence."),
             ("3️⃣ Recommendations", "See medicines, similar alternatives, precautions, diet and workout."),
             ("4️⃣ Download report", "Save a personalised PDF report to share with your doctor.")]
    for col, (t, d) in zip(st.columns(4), steps):
        col.markdown(f"<div class='card'><h4>{t}</h4><p>{d}</p></div>", unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    with left:
        top = DATA[SYMPTOMS].sum().sort_values(ascending=False).head(10)
        fig = px.bar(x=top.values, y=[pretty(s) for s in top.index], orientation="h", title="Most common symptoms in our data",
                     color=top.values, color_continuous_scale=["#c7d2fe", "#4f46e5"])
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"), xaxis_title="", yaxis_title="")
        st.plotly_chart(style_fig(fig), width="stretch")
    with right:
        sp = DATA.drop_duplicates("prognosis")["Specialist"].value_counts().head(8)
        fig = px.pie(values=sp.values, names=sp.index, hole=.55, title="Diseases by specialist", color_discrete_sequence=PALETTE)
        st.plotly_chart(style_fig(fig), width="stretch")


def page_diagnose(user):
    st.markdown("<div class='hero'><h1>🔍 Symptom Checker</h1><p>Fill in your details. The more symptoms you add, "
                "the more accurate the result.</p></div>", unsafe_allow_html=True)
    with st.form("diagnose"):
        c1, c2, c3, c4 = st.columns([1.4, .8, .9, .9])
        name = c1.text_input("Patient name", value=user["name"])
        age = c2.number_input("Age", 1, 110, 25)
        gender = c3.selectbox("Gender", ["Female", "Male", "Other"])
        duration = c4.number_input("Days with symptoms", 1, 90, 2)
        symptoms = st.multiselect("Symptoms (type to search)", SYMPTOMS, format_func=pretty,
                                  placeholder="e.g. itching, skin rash, high fever…")
        c5, c6 = st.columns([2, 1])
        allergies = c5.text_input("Known drug allergies (comma separated, optional)", placeholder="e.g. aspirin, penicillin")
        pregnant = c6.checkbox("Currently pregnant", help="Only used when gender is Female")
        go_btn = st.form_submit_button("🧠 Analyse symptoms", width="stretch")

    if go_btn:
        if len(symptoms) < 2:
            st.warning("Please select at least 2 symptoms for a reliable prediction.")
            return
        top = predict(symptoms)
        disease, conf = top[0]
        info = DB["diseases"][disease]
        sev = int(sum(WEIGHTS.get(s, 0) for s in symptoms))
        sev_level = "Mild" if sev <= 15 else "Moderate" if sev <= 30 else "Severe"
        allergy_list = [a.strip().lower() for a in allergies.split(",") if a.strip()]
        risk = risk_level(info["urgency"], sev, age, duration)
        notes = personal_notes(age, gender, pregnant, duration, allergy_list, info["medications"], info["urgency"], info["contagious"])
        st.session_state.last_result = dict(
            name=name, age=int(age), age_group=age_group(int(age)), gender=gender, duration=int(duration), symptoms=symptoms,
            symptoms_pretty=[pretty(s) for s in symptoms], disease=disease, confidence=conf, top=top, info=info,
            severity_score=sev, severity_level=sev_level, risk=risk, personal_notes=notes,
            time=datetime.now().strftime("%d %b %Y %H:%M"))
        st.session_state.setdefault("history", []).append(st.session_state.last_result)
        auth.log_activity(user, "prediction", ", ".join(symptoms), disease=disease, confidence=round(conf, 3),
                          severity=sev_level, age=int(age), gender=gender)

    r = st.session_state.get("last_result")
    if not r:
        st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)
        return
    info = r["info"]
    fg, bg = RISK_STYLE[r["risk"]]
    if r["risk"] == "Emergency":
        st.error("🚨 These symptoms may indicate an emergency. Please seek medical help immediately.")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown(f"""<div class='result'>
            <div style='font-size:.85rem;color:#6366f1;font-weight:600;text-transform:uppercase'>Most likely condition</div>
            <h2>{r['disease']}</h2>
            <p style='margin:8px 0 10px 0;color:#334155'>{info['description']}</p>
            <span class='badge' style='background:{bg};color:{fg}'>Risk: {r['risk']}</span>
            <span class='badge' style='background:#e0e7ff;color:#3730a3'>Confidence {r['confidence']:.0%}</span>
            <span class='badge' style='background:#ccfbf1;color:#115e59'>👨‍⚕️ {info['specialist']}</span>
            <span class='badge' style='background:#fef3c7;color:#92400e'>Severity {r['severity_score']} · {r['severity_level']}</span>
            <span class='badge' style='background:{"#fee2e2" if info["contagious"] == "Yes" else "#f1f5f9"};color:#334155'>
                Contagious: {info['contagious']}</span>
        </div>""", unsafe_allow_html=True)
    with right:
        fig = go.Figure(go.Bar(x=[p * 100 for _, p in r["top"]][::-1], y=[d for d, _ in r["top"]][::-1], orientation="h",
                               marker_color=["#a5b4fc", "#818cf8", "#4f46e5"][-len(r["top"]):],
                               text=[f"{p:.0%}" for _, p in r["top"]][::-1], textposition="outside"))
        fig.update_layout(title="Top 3 possibilities", xaxis=dict(range=[0, 115], title="Confidence %"))
        st.plotly_chart(style_fig(fig, 250), width="stretch")

    if r["personal_notes"]:
        st.markdown("#### 🎯 Personalised notes for you")
        for n in r["personal_notes"]:
            st.markdown(f"- {n}")

    t1, t2, t3, t4, t5 = st.tabs(["💊 Medicines", "🔄 Similar medicines", "🛡️ Precautions", "🥗 Diet", "🏃 Lifestyle"])
    with t1:
        st.markdown("".join(f"<span class='pill'>💊 {m}</span>" for m in info["medications"]), unsafe_allow_html=True)
        st.caption("Medicine classes commonly used for this condition. A doctor must confirm the right medicine and dose.")
    with t2:
        pick = st.selectbox("Find alternatives similar to", info["medications"], key="alt_pick")
        sim = similar_medicines(pick)
        if sim.empty:
            st.info("No similar medicines found.")
        else:
            st.dataframe(sim, hide_index=True, width="stretch",
                         column_config={"Similarity": st.column_config.ProgressColumn("Similarity", min_value=0, max_value=1, format="%.2f")})
    with t3:
        for i, p in enumerate(info["precautions"], 1):
            st.markdown(f"**{i}.** {p}")
    with t4:
        st.markdown("".join(f"<span class='pill' style='background:#f0fdf4;color:#166534;border-color:#bbf7d0'>🥗 {d}</span>"
                            for d in info["diet"]), unsafe_allow_html=True)
    with t5:
        for w in info["workout"]:
            st.markdown(f"- {w}")

    st.download_button("📄 Download PDF report", data=build_pdf(r), file_name=f"MediMatch_Report_{r['disease'].replace(' ', '_')}.pdf",
                       mime="application/pdf", width="stretch")
    st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)


def page_finder(user):
    st.markdown("<div class='hero'><h1>💊 Medicine Finder</h1><p>Content-based recommendations using NLTK stemming, "
                "CountVectorizer and cosine similarity.</p></div>", unsafe_allow_html=True)
    t1, t2 = st.tabs(["🔎 Search by description", "🔄 Similar medicines"])
    with t1:
        q = st.text_input("Describe the problem or the medicine you are looking for", "itchy red skin rash")
        if q.strip():
            res = text_search(q)
            if res.empty:
                st.info("No match. Try other words, for example 'fever body pain' or 'acne gel'.")
            else:
                st.dataframe(res, hide_index=True, width="stretch",
                             column_config={"Match": st.column_config.ProgressColumn("Match", min_value=0, max_value=1, format="%.2f")})
                auth.log_activity(user, "search", q)
    with t2:
        names = sorted(CATALOG["Medicine"].tolist(), key=str.lower)
        default = names.index("Fluconazole") if "Fluconazole" in names else 0
        med = st.selectbox("Choose a medicine", names, index=default)
        row = CATALOG[CATALOG["Medicine"] == med].iloc[0]
        st.markdown(f"<div class='card'><h4>{med}</h4><p><b>Used for:</b> {row.Used_For}<br>{row.Info}</p></div>", unsafe_allow_html=True)
        n = st.slider("How many recommendations", 3, 15, 6)
        sim = similar_medicines(med, n)
        st.write("")
        st.dataframe(sim, hide_index=True, width="stretch",
                     column_config={"Similarity": st.column_config.ProgressColumn("Similarity", min_value=0, max_value=1, format="%.2f")})


def page_history(user):
    st.markdown("<div class='hero'><h1>🗂️ My History</h1><p>Your checks from this session.</p></div>", unsafe_allow_html=True)
    hist = st.session_state.get("history", [])
    if not hist:
        st.info("No checks yet. Go to **Symptom Checker** to start.")
        return
    df = pd.DataFrame([{"Time": h["time"], "Condition": h["disease"], "Confidence": h["confidence"], "Risk": h["risk"],
                        "Severity": h["severity_level"], "Symptoms": ", ".join(h["symptoms_pretty"])} for h in hist][::-1])
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.0f%%")})
    st.download_button("⬇️ Download history (CSV)", df.to_csv(index=False), "my_history.csv", "text/csv")


def page_dashboard(user):
    st.markdown("<div class='hero'><h1>📊 Analytics Dashboard</h1><p>Dataset insights, our new columns and live app usage.</p></div>",
                unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    sev_f = f1.multiselect("Severity level", ["Mild", "Moderate", "Severe"], ["Mild", "Moderate", "Severe"])
    age_f = f2.multiselect("Age group", ["Child", "Young Adult", "Adult", "Senior"], ["Child", "Young Adult", "Adult", "Senior"])
    urg_f = f3.multiselect("Urgency", ["Routine", "Soon", "Emergency"], ["Routine", "Soon", "Emergency"])
    d = DATA[DATA.Severity_Level.isin(sev_f) & DATA.Age_Group.isin(age_f) & DATA.Urgency.isin(urg_f)]
    if d.empty:
        st.warning("No records match these filters.")
        return
    c = st.columns(4)
    kpi(c[0], f"{len(d):,}", "Patient records", "linear-gradient(135deg,#4f46e5,#7c3aed)")
    kpi(c[1], d["prognosis"].nunique(), "Diseases", "linear-gradient(135deg,#0d9488,#14b8a6)")
    kpi(c[2], f"{d['Patient_Age'].mean():.0f} yrs", "Average age", "linear-gradient(135deg,#f59e0b,#f97316)")
    kpi(c[3], f"{d['Severity_Score'].mean():.1f}", "Avg severity score", "linear-gradient(135deg,#ec4899,#db2777)")
    st.write("")
    a, b = st.columns(2)
    with a:
        vc = d.groupby("prognosis")["Patient_Age"].mean().sort_values(ascending=False).head(15).round(0)
        fig = px.bar(x=vc.values, y=vc.index, orientation="h", title="Average patient age by disease (top 15)", color=vc.values,
                     color_continuous_scale=["#99f6e4", "#0d9488"])
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"), xaxis_title="", yaxis_title="")
        st.plotly_chart(style_fig(fig, 430), width="stretch")
    with b:
        fig = px.sunburst(d, path=["Urgency", "Specialist"], title="Urgency → specialist", color="Urgency",
                          color_discrete_map={"Routine": "#14b8a6", "Soon": "#f59e0b", "Emergency": "#ef4444"})
        st.plotly_chart(style_fig(fig, 430), width="stretch")
    a, b = st.columns(2)
    with a:
        fig = px.histogram(d, x="Patient_Age", color="Severity_Level", nbins=25, title="Age distribution by severity",
                           color_discrete_map={"Mild": "#22c55e", "Moderate": "#f59e0b", "Severe": "#ef4444"}, barmode="stack")
        st.plotly_chart(style_fig(fig), width="stretch")
    with b:
        ct = d.groupby(["Age_Group", "Severity_Level"]).size().reset_index(name="Count")
        fig = px.bar(ct, x="Age_Group", y="Count", color="Severity_Level", title="Severity by age group", barmode="group",
                     category_orders={"Age_Group": ["Child", "Young Adult", "Adult", "Senior"], "Severity_Level": ["Mild", "Moderate", "Severe"]},
                     color_discrete_map={"Mild": "#22c55e", "Moderate": "#f59e0b", "Severe": "#ef4444"})
        st.plotly_chart(style_fig(fig), width="stretch")
    sev = d.groupby("prognosis")["Severity_Score"].mean().sort_values(ascending=False).head(12).reset_index()
    fig = px.bar(sev, x="prognosis", y="Severity_Score", title="Average severity score by disease (top 12)", color="Severity_Score",
                 color_continuous_scale=["#fde68a", "#ef4444"])
    fig.update_layout(coloraxis_showscale=False, xaxis_title="", xaxis_tickangle=-30)
    st.plotly_chart(style_fig(fig), width="stretch")

    st.subheader("📈 Live app usage")
    log = pd.DataFrame(auth.read_log())
    preds = log[log["action"] == "prediction"] if not log.empty else pd.DataFrame()
    if preds.empty:
        st.info("No predictions recorded yet. Usage charts appear here as people use the Symptom Checker.")
    else:
        c = st.columns(3)
        kpi(c[0], len(preds), "Predictions made", "linear-gradient(135deg,#4f46e5,#0d9488)")
        kpi(c[1], log["username"].nunique(), "Active users", "linear-gradient(135deg,#0ea5e9,#6366f1)")
        kpi(c[2], f"{pd.to_numeric(preds['confidence'], errors='coerce').mean():.0%}", "Avg confidence",
            "linear-gradient(135deg,#8b5cf6,#ec4899)")
        a, b = st.columns(2)
        trend = preds["disease"].value_counts().head(10)
        a.plotly_chart(style_fig(px.bar(x=trend.index, y=trend.values, title="Trending conditions (popularity ranking)",
                                        color_discrete_sequence=["#6366f1"]).update_layout(xaxis_title="", yaxis_title="Checks")),
                       width="stretch")
        preds = preds.assign(day=pd.to_datetime(preds["timestamp"]).dt.date)
        daily = preds.groupby("day").size().reset_index(name="Checks")
        b.plotly_chart(style_fig(px.line(daily, x="day", y="Checks", markers=True, title="Checks per day",
                                         color_discrete_sequence=["#0d9488"])), width="stretch")
    st.download_button("⬇️ Download filtered dataset (CSV)", d.to_csv(index=False), "medimatch_filtered_data.csv", "text/csv")


def page_models(user):
    st.markdown("<div class='hero'><h1>🤖 Model Performance</h1><p>Five models compared on unique symptom patterns "
                "(no duplicate leakage), with 5-fold cross validation and a robustness test.</p></div>", unsafe_allow_html=True)
    best = COMPARISON.iloc[0]
    c = st.columns(4)
    kpi(c[0], best["Model"], "Best model", "linear-gradient(135deg,#4f46e5,#7c3aed)")
    kpi(c[1], f"{best['Accuracy']:.0%}", "Test accuracy", "linear-gradient(135deg,#0d9488,#14b8a6)")
    kpi(c[2], f"{best['CV_Mean']:.0%}", "Cross-validation", "linear-gradient(135deg,#f59e0b,#f97316)")
    kpi(c[3], f"{best['Robustness']:.0%}", "Half symptoms hidden", "linear-gradient(135deg,#ec4899,#db2777)")
    st.write("")
    long = COMPARISON.melt(id_vars="Model", value_vars=["Accuracy", "F1", "CV_Mean", "Robustness"], var_name="Metric")
    fig = px.bar(long, x="Model", y="value", color="Metric", barmode="group", title="Model comparison",
                 color_discrete_sequence=PALETTE)
    fig.update_layout(yaxis=dict(range=[0, 1.08], tickformat=".0%"), yaxis_title="")
    st.plotly_chart(style_fig(fig, 420), width="stretch")
    show = COMPARISON.drop(columns=["Explainable"], errors="ignore")
    st.dataframe(show.style.format({k: "{:.3f}" for k in show.columns if k != "Model"}).background_gradient(cmap="Greens", subset=["Accuracy", "F1", "CV_Mean", "Robustness"]),
                 hide_index=True, width="stretch")
    st.caption("Why RandomForest? Three models reach 100% test accuracy because each disease has a distinct symptom pattern. "
               "RandomForest ties for the best robustness when half of the symptoms are missing, and it can explain which symptoms mattered.")
    figs = os.path.join(BASE, "reports", "figures")
    a, b = st.columns(2)
    for col, f, cap in [(a, "07_confusion_matrix.png", "Confusion matrix"), (b, "08_feature_importance.png", "Feature importance")]:
        p = os.path.join(figs, f)
        if os.path.exists(p):
            col.image(p, caption=cap, width="stretch")


def page_admin(user):
    st.markdown("<div class='hero'><h1>🛡️ Admin Panel</h1><p>Manage users and roles, and review activity.</p></div>", unsafe_allow_html=True)
    users = pd.DataFrame(auth.list_users())
    log = pd.DataFrame(auth.read_log())
    c = st.columns(3)
    kpi(c[0], len(users), "Registered users", "linear-gradient(135deg,#4f46e5,#7c3aed)")
    kpi(c[1], len(log), "Logged actions", "linear-gradient(135deg,#0d9488,#14b8a6)")
    kpi(c[2], int((log["action"] == "prediction").sum()) if not log.empty else 0, "Predictions", "linear-gradient(135deg,#f59e0b,#f97316)")
    st.write("")
    st.subheader("👥 Users")
    st.dataframe(users, hide_index=True, width="stretch")
    with st.form("roles"):
        c1, c2 = st.columns(2)
        who = c1.selectbox("User", users["username"].tolist())
        role = c2.selectbox("New role", auth.ROLES)
        if st.form_submit_button("Update role"):
            if who == user["username"]:
                st.error("You cannot change your own role.")
            else:
                auth.set_role(who, role)
                auth.log_activity(user, "role_change", f"{who} -> {role}")
                st.success(f"{who} is now {role}.")
                st.rerun()
    st.subheader("📜 Activity log")
    if log.empty:
        st.info("No activity yet.")
    else:
        st.dataframe(log.iloc[::-1], hide_index=True, width="stretch")
        st.download_button("⬇️ Download activity log", log.to_csv(index=False), "activity_log.csv", "text/csv")


def page_about(user):
    st.markdown("<div class='hero'><h1>ℹ️ About MediMatch AI</h1><p>Zidio Development internship project: "
                "Personalized Medicine Recommendation System.</p></div>", unsafe_allow_html=True)
    a, b = st.columns(2)
    a.markdown("""
#### 🧩 How it is built
- **Dataset:** public *Medicine Recommendation System* dataset (Kaggle), 41 diseases and 132 symptoms
- **Our additions:** Severity score and level, symptom count, age, age group, gender, specialist, contagious flag and urgency
- **Data fixes:** cleaned disease names and corrected a shifted-row error in the medicines file
- **Disease model:** SVC, RandomForest, GradientBoosting, KNN and Naive Bayes compared; RandomForest selected
- **Medicine engine:** NLTK Porter stemming + CountVectorizer + cosine similarity over 1,100+ medicines
""")
    b.markdown("""
#### 🛠️ Tech stack
- Python, Pandas, NumPy, scikit-learn, NLTK
- Matplotlib, Seaborn, Plotly
- Streamlit with custom CSS, fpdf2 for PDF reports
- Pickle for model files, GitHub and Streamlit Community Cloud for hosting

#### 👥 Roles
- **User:** symptom checker, medicine finder, history
- **Analyst:** + analytics dashboard and model performance
- **Admin:** + user management and activity log
""")
    st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)


PAGES = {
    "🏠 Home": (page_home, auth.ROLES),
    "🔍 Symptom Checker": (page_diagnose, auth.ROLES),
    "💊 Medicine Finder": (page_finder, auth.ROLES),
    "🗂️ My History": (page_history, auth.ROLES),
    "📊 Analytics Dashboard": (page_dashboard, ["Analyst", "Admin"]),
    "🤖 Model Performance": (page_models, ["Analyst", "Admin"]),
    "🛡️ Admin Panel": (page_admin, ["Admin"]),
    "ℹ️ About": (page_about, auth.ROLES),
}


def main():
    user = st.session_state.get("user")
    if not user:
        login_page()
        return
    with st.sidebar:
        st.markdown("## 🩺 MediMatch AI")
        st.markdown(f"**{user['name']}**<br><span style='background:rgba(255,255,255,.15);padding:2px 10px;border-radius:999px;"
                    f"font-size:.8rem'>{user['role']} account</span>", unsafe_allow_html=True)
        st.divider()
        allowed = [p for p, (_, roles) in PAGES.items() if user["role"] in roles]
        choice = st.radio("Navigate", allowed, label_visibility="collapsed")
        st.divider()
        if st.button("🚪 Logout", width="stretch"):
            auth.log_activity(user, "logout")
            st.session_state.clear()
            st.rerun()
        st.caption("Educational project. Not a substitute for professional medical advice.")
    PAGES[choice][0](user)


main()
