# codebasics ML course: codebasics.io, all rights reserverd

import streamlit as st
from prediction_helper import predict

# ---------------------------------------------------------------- page setup
st.set_page_config(
    page_title='Health Insurance Cost Predictor',
    page_icon='🩺',
    layout='centered',
    initial_sidebar_state='collapsed'
)

st.markdown(
    """
    <style>
      /* tighten the default top padding so the hero sits higher */
      .block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1000px; }

      /* hero banner */
      .hero {
          background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #a855f7 100%);
          border-radius: 18px;
          padding: 2rem 2rem 1.75rem 2rem;
          margin-bottom: 1.75rem;
          box-shadow: 0 10px 30px rgba(79, 70, 229, 0.28);
      }
      .hero h1 {
          color: #ffffff;
          font-size: 2.1rem;
          font-weight: 700;
          margin: 0 0 .4rem 0;
          line-height: 1.2;
      }
      .hero p {
          color: rgba(255, 255, 255, 0.88);
          font-size: 1rem;
          margin: 0;
      }

      /* section headings */
      .section-title {
          font-size: 1.05rem;
          font-weight: 600;
          letter-spacing: .02em;
          margin: 0 0 .75rem 0;
          opacity: .9;
      }

      /* primary action button */
      div.stButton > button {
          background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
          color: #ffffff;
          border: none;
          border-radius: 12px;
          padding: .7rem 1rem;
          font-size: 1.02rem;
          font-weight: 600;
          transition: transform .12s ease, box-shadow .12s ease, filter .12s ease;
          box-shadow: 0 6px 18px rgba(79, 70, 229, 0.30);
      }
      div.stButton > button:hover {
          transform: translateY(-1px);
          filter: brightness(1.06);
          box-shadow: 0 10px 24px rgba(79, 70, 229, 0.38);
          color: #ffffff;
      }
      div.stButton > button:active { transform: translateY(0); }

      /* result card */
      .result-card {
          background: linear-gradient(135deg, #0f9d58 0%, #10b981 55%, #34d399 100%);
          border-radius: 18px;
          padding: 1.6rem 1.8rem;
          margin-top: 1.5rem;
          text-align: center;
          box-shadow: 0 10px 30px rgba(16, 185, 129, 0.30);
      }
      .result-card .label {
          color: rgba(255, 255, 255, 0.90);
          font-size: .95rem;
          font-weight: 500;
          letter-spacing: .06em;
          text-transform: uppercase;
          margin-bottom: .35rem;
      }
      .result-card .value {
          color: #ffffff;
          font-size: 2.6rem;
          font-weight: 700;
          line-height: 1.1;
      }
      .result-card .note {
          color: rgba(255, 255, 255, 0.85);
          font-size: .85rem;
          margin-top: .5rem;
      }

      /* footer */
      .footer-note {
          text-align: center;
          font-size: .82rem;
          opacity: .6;
          margin-top: 2.5rem;
      }

      /* author credit */
      .credit {
          text-align: center;
          margin-top: 1.75rem;
          padding-top: 1.25rem;
          border-top: 1px solid rgba(128, 128, 128, 0.25);
      }
      .credit .made-by {
          font-size: .95rem;
          font-weight: 600;
          margin-bottom: .6rem;
      }
      .credit .made-by .name {
          background: linear-gradient(135deg, #4f46e5 0%, #a855f7 100%);
          -webkit-background-clip: text;
          background-clip: text;
          -webkit-text-fill-color: transparent;
      }
      .credit .links {
          display: flex;
          justify-content: center;
          flex-wrap: wrap;
          gap: .6rem;
      }
      .credit .links a {
          display: inline-flex;
          align-items: center;
          gap: .4rem;
          font-size: .85rem;
          font-weight: 500;
          text-decoration: none;
          padding: .4rem .9rem;
          border-radius: 999px;
          border: 1px solid rgba(128, 128, 128, 0.30);
          color: inherit;
          transition: transform .12s ease, border-color .12s ease, background .12s ease;
      }
      .credit .links a:hover {
          transform: translateY(-1px);
          border-color: #7c3aed;
          background: rgba(124, 58, 237, 0.10);
          text-decoration: none;
      }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------------------------- header
st.markdown(
    """
    <div class="hero">
        <h1>🩺 Health Insurance Cost Predictor</h1>
        <p>Share a few details about yourself and get an instant estimate of your annual premium.</p>
    </div>
    """,
    unsafe_allow_html=True
)

categorical_options = {
    'Gender': ['Male', 'Female'],
    'Marital Status': ['Unmarried', 'Married'],
    'BMI Category': ['Normal', 'Obesity', 'Overweight', 'Underweight'],
    'Smoking Status': ['No Smoking', 'Regular', 'Occasional'],
    'Employment Status': ['Salaried', 'Self-Employed', 'Freelancer', ''],
    'Region': ['Northwest', 'Southeast', 'Northeast', 'Southwest'],
    'Medical History': [
        'No Disease', 'Diabetes', 'High blood pressure', 'Diabetes & High blood pressure',
        'Thyroid', 'Heart disease', 'High blood pressure & Heart disease', 'Diabetes & Thyroid',
        'Diabetes & Heart disease'
    ],
    'Insurance Plan': ['Bronze', 'Silver', 'Gold']
}

# ------------------------------------------------------------ personal block
with st.container(border=True):
    st.markdown('<div class="section-title">👤 Personal Details</div>', unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)
    with p1:
        age = st.number_input('Age', min_value=18, step=1, max_value=100)
    with p2:
        gender = st.selectbox('Gender', categorical_options['Gender'])
    with p3:
        marital_status = st.selectbox('Marital Status', categorical_options['Marital Status'])

    p4, p5, _ = st.columns(3)
    with p4:
        number_of_dependants = st.number_input('Number of Dependants', min_value=0, step=1, max_value=20)
    with p5:
        region = st.selectbox('Region', categorical_options['Region'])

# ----------------------------------------------------------- financial block
with st.container(border=True):
    st.markdown('<div class="section-title">💼 Financial & Plan Details</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    with f1:
        income_lakhs = st.number_input('Income in Lakhs', step=1, min_value=0, max_value=200)
    with f2:
        employment_status = st.selectbox('Employment Status', categorical_options['Employment Status'])
    with f3:
        insurance_plan = st.selectbox('Insurance Plan', categorical_options['Insurance Plan'])

# -------------------------------------------------------------- health block
with st.container(border=True):
    st.markdown('<div class="section-title">❤️ Health Details</div>', unsafe_allow_html=True)

    h1, h2, h3 = st.columns(3)
    with h1:
        bmi_category = st.selectbox('BMI Category', categorical_options['BMI Category'])
    with h2:
        smoking_status = st.selectbox('Smoking Status', categorical_options['Smoking Status'])
    with h3:
        genetical_risk = st.number_input('Genetical Risk', step=1, min_value=0, max_value=5)

    medical_history = st.selectbox('Medical History', categorical_options['Medical History'])

# Create a dictionary for input values
input_dict = {
    'Age': age,
    'Number of Dependants': number_of_dependants,
    'Income in Lakhs': income_lakhs,
    'Genetical Risk': genetical_risk,
    'Insurance Plan': insurance_plan,
    'Employment Status': employment_status,
    'Gender': gender,
    'Marital Status': marital_status,
    'BMI Category': bmi_category,
    'Smoking Status': smoking_status,
    'Region': region,
    'Medical History': medical_history
}

# Button to make prediction
st.write('')
if st.button('Predict Insurance Cost', use_container_width=True):
    prediction = predict(input_dict)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="label">Predicted Health Insurance Cost</div>
            <div class="value">₹ {prediction:,}</div>
            <div class="note">Estimated annual premium based on the details provided</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    '<div class="footer-note">Estimates are generated by a machine learning model and are for guidance only.</div>',
    unsafe_allow_html=True
)

# -------------------------------------------------------------------- credit
st.markdown(
    """
    <div class="credit">
        <div class="made-by">Made by <span class="name">Pankaj</span></div>
        <div class="links">
            <a href="https://www.linkedin.com/in/pankaj-kumar721/" target="_blank" rel="noopener noreferrer">
                💼 LinkedIn
            </a>
            <a href="mailto:pankaj721784@gmail.com">
                ✉️ pankaj721784@gmail.com
            </a>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
