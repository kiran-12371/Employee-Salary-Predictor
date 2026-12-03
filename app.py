from pathlib import Path
import math

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "regression_pipeline.joblib"

st.set_page_config(
    page_title="Employee Salary Predictor",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        :root {
            --navy: #102a43;
            --navy-deep: #0b1f33;
            --blue: #245b8f;
            --ink: #172b40;
            --muted: #62758a;
            --line: #dce5ee;
            --surface: #ffffff;
            --canvas: #f3f6fa;
        }

        .stApp {background: var(--canvas); color: var(--ink);}
        [data-testid="stHeader"] {background: transparent;}
        .block-container {
            max-width: 1120px;
            padding: 2.25rem 2.4rem 3.5rem;
        }

        section[data-testid="stSidebar"] {background: var(--navy-deep);}
        section[data-testid="stSidebar"] > div {background: var(--navy-deep);}
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
            color: #d6e0ea;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {color: #ffffff;}
        .sidebar-brand {
            padding: .35rem 0 1.3rem;
            border-bottom: 1px solid rgba(219, 232, 245, .18);
            margin-bottom: 1.4rem;
        }
        .sidebar-kicker {
            color: #9db9d3;
            font-size: .7rem;
            font-weight: 750;
            letter-spacing: .16em;
            text-transform: uppercase;
            margin-bottom: .55rem;
        }
        .sidebar-title {color: #fff; font-size: 1.28rem; font-weight: 720;}
        .sidebar-copy {color: #c1d0df; font-size: .9rem; line-height: 1.6; margin-top: .5rem;}
        .sidebar-model {
            border: 1px solid rgba(219, 232, 245, .18);
            background: rgba(255, 255, 255, .055);
            border-radius: 12px;
            padding: .9rem 1rem;
            margin: 1rem 0 1.35rem;
        }
        .sidebar-model-label {color: #9db9d3; font-size: .72rem; text-transform: uppercase;
            letter-spacing: .1em; font-weight: 700;}
        .sidebar-model-name {color: #fff; font-size: .9rem; font-weight: 650; margin-top: .35rem;}
        .sidebar-note {
            border-left: 3px solid #7ba7d1;
            padding: .2rem 0 .2rem .8rem;
            color: #c1d0df;
            font-size: .84rem;
            line-height: 1.55;
        }

        .hero {
            position: relative;
            overflow: hidden;
            padding: 2rem 2.2rem;
            border-radius: 20px;
            margin-bottom: 1.45rem;
            color: #fff;
            background: linear-gradient(118deg, #102a43 0%, #163f67 62%, #245b8f 100%);
            box-shadow: 0 16px 36px rgba(16, 42, 67, .13);
        }
        .hero::after {
            content: "";
            position: absolute;
            width: 240px;
            height: 240px;
            right: -70px;
            top: -120px;
            border: 1px solid rgba(255, 255, 255, .16);
            border-radius: 50%;
            box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 58px rgba(255,255,255,.025);
        }
        .hero-kicker {
            color: #bed3e7;
            font-size: .74rem;
            font-weight: 750;
            letter-spacing: .17em;
            text-transform: uppercase;
            margin-bottom: .75rem;
        }
        .hero h1 {color: #fff; font-size: clamp(1.9rem, 4vw, 2.65rem); line-height: 1.12;
            letter-spacing: -.035em; margin: 0 0 .65rem;}
        .hero p {color: #d9e6f2; font-size: 1.02rem; line-height: 1.65;
            margin: 0; max-width: 650px;}
        .section-heading {color: var(--ink); font-size: 1.22rem; font-weight: 720;
            letter-spacing: -.02em; margin: .25rem 0 .2rem;}
        .section-description {color: var(--muted); font-size: .91rem; margin-bottom: 1.05rem;}

        div[data-testid="stForm"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 1.35rem 1.5rem .75rem;
            box-shadow: 0 8px 24px rgba(16, 42, 67, .045);
        }
        div[data-testid="stTextInput"] label,
        div[data-testid="stSelectbox"] label,
        div[data-testid="stNumberInput"] label {
            color: #344b61;
            font-size: .88rem;
            font-weight: 650;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stNumberInput"] input {
            border-radius: 10px;
            background: #fbfcfe;
        }
        div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
            border-radius: 10px;
            background: #fbfcfe;
        }
        div[data-testid="stFormSubmitButton"] button {
            min-height: 3.05rem;
            border: 0;
            border-radius: 11px;
            color: #fff;
            background: linear-gradient(100deg, #102a43, #245b8f);
            font-size: .98rem;
            font-weight: 700;
            box-shadow: 0 7px 16px rgba(22, 63, 103, .2);
            transition: transform .15s ease, box-shadow .15s ease;
        }
        div[data-testid="stFormSubmitButton"] button:hover {
            color: #fff;
            border: 0;
            transform: translateY(-1px);
            box-shadow: 0 10px 20px rgba(22, 63, 103, .26);
        }

        .result-card {
            margin-top: 1.4rem;
            padding: 1.45rem 1.65rem;
            border: 1px solid #cbdceb;
            border-radius: 18px;
            background: linear-gradient(135deg, #ffffff 0%, #f5f9fd 100%);
            box-shadow: 0 12px 28px rgba(16, 42, 67, .075);
        }
        .result-topline {display: flex; align-items: center; gap: .55rem;
            color: #42617f; font-size: .75rem; font-weight: 750;
            letter-spacing: .12em; text-transform: uppercase;}
        .result-check {display: inline-flex; align-items: center; justify-content: center;
            width: 1.35rem; height: 1.35rem; border-radius: 50%; color: #fff;
            background: #2f6d58; font-size: .78rem; letter-spacing: 0;}
        .result-value {color: var(--navy); font-size: clamp(2rem, 5vw, 3rem);
            font-weight: 760; letter-spacing: -.045em; line-height: 1.15; margin: .65rem 0 .35rem;}
        .result-caption {color: var(--muted); font-size: .9rem;}
        .footer-note {color: #75869a; font-size: .79rem; text-align: center;
            margin-top: 1.5rem;}

        @media (max-width: 760px) {
            .block-container {padding: 1.35rem 1rem 2.5rem;}
            .hero {padding: 1.55rem 1.3rem; border-radius: 16px;}
            div[data-testid="stForm"] {padding: 1rem .95rem .55rem; border-radius: 15px;}
            .result-card {padding: 1.2rem 1.15rem;}
        }
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <div class="sidebar-kicker">Portfolio project</div>
          <div class="sidebar-title">Salary Insights</div>
          <div class="sidebar-copy">A simple, data-informed estimate of employee base salary.</div>
        </div>
        <div class="sidebar-model">
          <div class="sidebar-model-label">Prediction pipeline</div>
          <div class="sidebar-model-name">Regression pipeline · joblib</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Project overview")
    st.markdown(
        "Uses the saved regression pipeline to estimate **Base Salary** from employee role and pay details."
    )
    st.markdown("### Employee inputs")
    st.markdown(
        "Department · Division · Gender · Grade  \n"
        "Overtime Pay · Longevity Pay"
    )
    st.markdown(
        """
        <div class="sidebar-note">
          Enter department, division, and grade as they appear in your employee data for the most useful estimate.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(" ")
    st.caption("Built with Streamlit, pandas, and a saved scikit-learn pipeline.")


st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Employee compensation analytics</div>
      <h1>Employee Salary Predictor</h1>
      <p>Enter a few employee details to get a quick estimate of base salary from the trained regression pipeline.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-heading">Employee details</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-description">Complete each field below. Pay amounts are entered in dollars.</div>',
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(model_path: str):
    """Load the existing fitted pipeline once for the Streamlit session."""
    return joblib.load(model_path)


with st.form("salary_prediction_form"):
    left, right = st.columns(2, gap="large")
    with left:
        department = st.text_input("Department", placeholder="e.g. HHS")
        division = st.text_input(
            "Division", placeholder="e.g. Public Health Services"
        )
        gender = st.selectbox("Gender", options=["F", "M"])
    with right:
        grade = st.text_input("Grade", placeholder="e.g. 24")
        overtime_pay = st.number_input(
            "Overtime Pay ($)", min_value=0.0, value=0.0, step=100.0, format="%.2f"
        )
        longevity_pay = st.number_input(
            "Longevity Pay ($)", min_value=0.0, value=0.0, step=100.0, format="%.2f"
        )

    submitted = st.form_submit_button(
        "Predict Salary", type="primary", use_container_width=True
    )

if submitted:
    missing_fields = [
        name
        for name, value in (
            ("Department", department),
            ("Division", division),
            ("Grade", grade),
        )
        if not value.strip()
    ]

    if missing_fields:
        st.error("Please fill in: " + ", ".join(missing_fields) + ".")
    elif not MODEL_PATH.is_file():
        st.error(
            f"The saved model was not found at `{MODEL_PATH}`. "
            "Keep regression_pipeline.joblib next to app.py."
        )
    else:
        try:
            model = load_model(str(MODEL_PATH))
            employee = pd.DataFrame(
                [
                    {
                        "Department": department.strip(),
                        "Division": division.strip(),
                        "Gender": gender,
                        "Grade": grade.strip(),
                        "Overtime_Pay": overtime_pay,
                        "Longevity_Pay": longevity_pay,
                    }
                ]
            )
            prediction = float(model.predict(employee)[0])
            if not math.isfinite(prediction):
                raise ValueError("The model returned a non-finite prediction.")

            st.markdown(
                f"""
                <div class="result-card" role="status" aria-live="polite">
                  <div class="result-topline"><span class="result-check">✓</span> Prediction complete</div>
                  <div class="result-value">${prediction:,.2f}</div>
                  <div class="result-caption">Predicted Base Salary</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"Could not generate a prediction: {exc}")

st.markdown(
    '<div class="footer-note">Salary estimate generated from the saved regression pipeline.</div>',
    unsafe_allow_html=True,
)
