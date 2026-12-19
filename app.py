import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from sqlalchemy import text

# 1. Page Config
st.set_page_config(
    page_title="MediCost Pro | Insurance Estimator",
    page_icon="🛡️",
    layout="centered"
)

# 2. Clean SaaS UI Styling
st.markdown("""
<style>
    #MainMenu, header, footer {visibility: hidden;}
    .stApp {
        background: linear-gradient(135deg, #F1F5F9 0%, #E2E8F0 100%);
        font-family: 'Inter', sans-serif;
    }
    .brand-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #2563EB, #4F46E5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .brand-sub {
        color: #64748B;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .result-card {
        background: linear-gradient(135deg, #EFF6FF 0%, #EEF2FF 100%);
        border: 1px solid #BFDBFE;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-top: 18px;
    }
    .result-amount {
        font-size: 2.4rem;
        font-weight: 800;
        color: #1D4ED8;
        margin: 6px 0;
    }
</style>
""", unsafe_allow_html=True)

# 3. Load ML Model & Scaler
@st.cache_resource
def load_artifacts():
    model = joblib.load('insurance_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_artifacts()

# 4. Direct MySQL Workbench Connection (with automatic SQLite fallback for Cloud)
MYSQL_URL = "mysql+mysqlconnector://root:root123@localhost:3306/medicost_db"  # <-- Unga MySQL password podunga!

try:
    conn = st.connection("medicost_sql", type="sql", url=MYSQL_URL)
    with conn.session as s:
        s.execute(text('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp VARCHAR(50),
                patient_name VARCHAR(100),
                age INT,
                sex VARCHAR(10),
                bmi FLOAT,
                children INT,
                smoker VARCHAR(10),
                region VARCHAR(20),
                predicted_cost_usd FLOAT
            )
        '''))
        s.commit()
    DB_MODE = "MySQL Workbench (medicost_db)"
except Exception:
    conn = st.connection("medicost_sql", type="sql", url="sqlite:///medicost_records.db")
    with conn.session as s:
        s.execute(text('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                patient_name TEXT,
                age INTEGER,
                sex TEXT,
                bmi REAL,
                children INTEGER,
                smoker TEXT,
                region TEXT,
                predicted_cost_usd REAL
            )
        '''))
        s.commit()
    DB_MODE = "SQLite Cloud Fallback"

def save_prediction(name, age, sex, bmi, children, smoker, region, cost):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with conn.session as s:
        s.execute(
            text('''
                INSERT INTO predictions (timestamp, patient_name, age, sex, bmi, children, smoker, region, predicted_cost_usd)
                VALUES (:ts, :name, :age, :sex, :bmi, :children, :smoker, :region, :cost)
            '''),
            {
                "ts": now,
                "name": name,
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "children": children,
                "smoker": smoker,
                "region": region,
                "cost": round(cost, 2)
            }
        )
        s.commit()

# Session state to prevent duplicate saves on rerun/currency switch
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# 5. Header & Currency Switcher
st.markdown('<div class="brand-title">🛡️ MediCost Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="brand-sub">Instant Medical Insurance Cost Estimator</div>', unsafe_allow_html=True)

currency = st.radio("Select Currency", ["USD ($)", "INR (₹)"], horizontal=True)
rate = 84.0 if currency == "INR (₹)" else 1.0
sym = "₹" if currency == "INR (₹)" else "$"

# 6. Direct Input Form
with st.form("prediction_form"):
    patient_name = st.text_input("Patient Full Name", placeholder="Enter patient name (e.g., Karthik)")

    c1, c2 = st.columns(2)
    age = c1.number_input("Age (Years)", min_value=18, max_value=65, value=30, step=1)
    sex = c2.selectbox("Gender", ["Male", "Female"])

    c3, c4 = st.columns(2)
    bmi = c3.number_input("BMI (Body Mass Index)", min_value=15.0, max_value=55.0, value=25.0, step=0.1)
    children = c4.number_input("Children / Dependents", min_value=0, max_value=5, value=0, step=1)

    c5, c6 = st.columns(2)
    smoker = c5.selectbox("Smoker?", ["No", "Yes"])
    region = c6.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

    submitted = st.form_submit_button("Calculate Insurance Cost", use_container_width=True, type="primary")

# 7. Calculate & Save ONLY ONCE per button click
if submitted:
    clean_name = patient_name.strip() if patient_name.strip() else "Guest Patient"

    sex_num = 1 if sex == "Male" else 0
    smoker_num = 1 if smoker == "Yes" else 0
    obese = 1 if bmi >= 30 else 0
    smoker_obese = smoker_num * obese

    input_df = pd.DataFrame({
        'age': age,
        'sex': sex_num,
        'bmi': bmi,
        'children': children,
        'smoker': smoker_num,
        'region_northwest': 1 if region == "northwest" else 0,
        'region_southeast': 1 if region == "southeast" else 0,
        'region_southwest': 1 if region == "southwest" else 0,
        'obese': obese,
        'smoker_obese': smoker_obese
    }, index=[0])

    input_df[['age', 'bmi', 'children']] = scaler.transform(input_df[['age', 'bmi', 'children']])
    annual_usd = max(1200.0, float(model.predict(input_df)[0]))

    # Save to DB strictly once when button is clicked
    save_prediction(clean_name, age, sex, bmi, children, smoker, region, annual_usd)

    # Store result in session_state so switching USD/INR won't re-insert into DB!
    st.session_state.last_result = {
        "name": clean_name,
        "annual_usd": annual_usd
    }

# 8. Display Result from Session State (Switching USD/INR updates display without duplicate DB insert)
if st.session_state.last_result:
    res = st.session_state.last_result
    annual_usd = res["annual_usd"]
    display_annual = annual_usd * rate
    display_monthly = display_annual / 12
    risk = "🟢 Low Risk" if annual_usd < 10000 else ("🟡 Moderate Risk" if annual_usd < 25000 else "🔴 High Risk")

    st.markdown(f"""
    <div class="result-card">
        <div style="font-size:0.85rem; color:#475569; font-weight:700;">QUOTE FOR {res['name'].upper()} • {risk}</div>
        <div class="result-amount">{sym}{display_annual:,.2f}</div>
        <div style="color:#64748B; font-size:0.95rem;">Approx. <b>{sym}{display_monthly:,.2f} / month</b></div>
    </div>
    """, unsafe_allow_html=True)

# 9. Secret Admin SQL Viewer (Open URL with ?admin=true)
if st.query_params.get("admin") == "true":
    st.divider()
    st.subheader(f"🔐 Admin Database Records ({DB_MODE})")
    df_sql = conn.query("SELECT * FROM predictions ORDER BY id DESC;", ttl=0)
    if not df_sql.empty:
        st.dataframe(df_sql, use_container_width=True)
        csv = df_sql.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download SQL Records (CSV)", csv, "medicost_sql_records.csv", "text/csv")
    else:
        st.info("No records saved in database yet.")
