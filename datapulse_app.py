# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║        DataPulse Analytics Platform  ·  Streamlit v2.0                       ║
# ║  EDA · ML Predictions · Live Weather · AI Chatbot · Multi-Dataset Upload     ║
# ║  Vikas Chauhan · IILM University                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
#
#  INSTALL:
#      pip install streamlit pandas numpy plotly scikit-learn requests anthropic seaborn
#
#  RUN:
#      streamlit run datapulse_app.py
#
#  API KEYS (paste in sidebar Settings or set as env vars):
#      OWM_KEY       — OpenWeatherMap  (https://openweathermap.org/api)
#      ANTHROPIC_KEY — Anthropic Claude (https://console.anthropic.com/)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import requests
import datetime
import warnings
import io
import json
import math
import re
import uuid

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

# ── API DEFAULTS ──────────────────────────────────────────────────────────────
_DEFAULT_OWM = "d9b679563f144c2e8e7143425260402"
_DEFAULT_ANT = ""

OWM_CURR = "https://api.openweathermap.org/data/2.5/weather"
OWM_FORE = "https://api.openweathermap.org/data/2.5/forecast"

# ── LOCATION DICTIONARIES ─────────────────────────────────────────────────────
INDIA = {
    "Andhra Pradesh": ("Amaravati","IN"), "Arunachal Pradesh": ("Itanagar","IN"),
    "Assam": ("Dispur","IN"), "Bihar": ("Patna","IN"), "Chhattisgarh": ("Raipur","IN"),
    "Goa": ("Panaji","IN"), "Gujarat": ("Gandhinagar","IN"), "Haryana": ("Chandigarh","IN"),
    "Himachal Pradesh": ("Shimla","IN"), "Jharkhand": ("Ranchi","IN"),
    "Karnataka": ("Bengaluru","IN"), "Kerala": ("Thiruvananthapuram","IN"),
    "Madhya Pradesh": ("Bhopal","IN"), "Maharashtra": ("Mumbai","IN"),
    "Manipur": ("Imphal","IN"), "Meghalaya": ("Shillong","IN"), "Mizoram": ("Aizawl","IN"),
    "Nagaland": ("Kohima","IN"), "Odisha": ("Bhubaneswar","IN"),
    "Punjab": ("Chandigarh","IN"), "Rajasthan": ("Jaipur","IN"),
    "Sikkim": ("Gangtok","IN"), "Tamil Nadu": ("Chennai","IN"),
    "Telangana": ("Hyderabad","IN"), "Tripura": ("Agartala","IN"),
    "Uttar Pradesh": ("Lucknow","IN"), "Uttarakhand": ("Dehradun","IN"),
    "West Bengal": ("Kolkata","IN"), "Delhi (NCT)": ("New Delhi","IN"),
    "Jammu & Kashmir": ("Srinagar","IN"), "Ladakh": ("Leh","IN"),
}

WORLD = {
    "France": ("Paris","FR"), "Germany": ("Berlin","DE"), "Japan": ("Tokyo","JP"),
    "Australia": ("Canberra","AU"), "Canada": ("Ottawa","CA"), "Brazil": ("Brasilia","BR"),
    "Russia": ("Moscow","RU"), "China": ("Beijing","CN"), "UAE": ("Abu Dhabi","AE"),
    "UK": ("London","GB"), "Italy": ("Rome","IT"), "Spain": ("Madrid","ES"),
    "South Korea": ("Seoul","KR"), "Mexico": ("Mexico City","MX"),
    "Argentina": ("Buenos Aires","AR"), "South Africa": ("Pretoria","ZA"),
    "Egypt": ("Cairo","EG"), "Turkey": ("Ankara","TR"), "Indonesia": ("Jakarta","ID"),
    "Singapore": ("Singapore","SG"), "Thailand": ("Bangkok","TH"),
    "Netherlands": ("Amsterdam","NL"), "Sweden": ("Stockholm","SE"),
    "Norway": ("Oslo","NO"), "Switzerland": ("Bern","CH"), "Portugal": ("Lisbon","PT"),
    "Greece": ("Athens","GR"), "Poland": ("Warsaw","PL"), "Ukraine": ("Kyiv","UA"),
    "Pakistan": ("Islamabad","PK"), "Bangladesh": ("Dhaka","BD"),
    "Sri Lanka": ("Colombo","LK"), "Nepal": ("Kathmandu","NP"),
    "Malaysia": ("Kuala Lumpur","MY"), "Philippines": ("Manila","PH"),
    "Vietnam": ("Hanoi","VN"), "Saudi Arabia": ("Riyadh","SA"),
    "Iran": ("Tehran","IR"), "Iraq": ("Baghdad","IQ"),
    "Israel": ("Jerusalem","IL"), "Nigeria": ("Abuja","NG"),
    "Kenya": ("Nairobi","KE"), "Ethiopia": ("Addis Ababa","ET"),
    "Ghana": ("Accra","GH"), "Tanzania": ("Dodoma","TZ"),
    "Morocco": ("Rabat","MA"), "Algeria": ("Algiers","DZ"),
    "New Zealand": ("Wellington","NZ"), "Colombia": ("Bogota","CO"), 
    "Chile": ("Santiago","CL"), "Peru": ("Lima","PE"), "Venezuela": ("Caracas","VE"),
}

MOS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
MNAMES = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

ICON_MAP = {
    "01d":"☀️","01n":"🌙","02d":"🌤️","02n":"🌤️","03d":"☁️","03n":"☁️",
    "04d":"☁️","04n":"☁️","09d":"🌧️","09n":"🌧️","10d":"🌦️","10n":"🌧️",
    "11d":"⛈️","11n":"⛈️","13d":"❄️","13n":"❄️","50d":"🌫️","50n":"🌫️",
}

# ── UNIQUE KEY COUNTER (fixes DuplicateElementId) ─────────────────────────────
_key_counter = 0
def _uid(prefix="chart"):
    """Generate a guaranteed-unique key for every Streamlit widget/chart call."""
    global _key_counter
    _key_counter += 1
    return f"{prefix}_{_key_counter}"

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & CSS
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataPulse Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"] {
  background: #F7F4EF !important;
  font-family: 'Space Grotesk', sans-serif;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1rem 2rem 3rem; }

[data-testid="stSidebar"] {
  background: #FFFFFF !important;
  border-right: 1px solid rgba(0,0,0,0.08) !important;
}
[data-testid="stSidebar"] * { color: #5C5751 !important; }

[data-testid="metric-container"] {
  background: #FFFFFF; border: 1px solid rgba(0,0,0,0.08);
  border-radius: 14px; padding: 1rem 1.2rem;
  transition: border-color .2s, transform .2s;
}
[data-testid="metric-container"]:hover {
  border-color: rgba(45,90,39,0.3); transform: translateY(-2px);
}
[data-testid="stMetricValue"] {
  font-family: 'Space Grotesk', sans-serif !important;
  font-size: 1.8rem !important; font-weight: 700 !important; color: #1A1714 !important;
}
[data-testid="stMetricLabel"] {
  font-size: .62rem; color: #9C9690 !important;
  font-family: 'DM Mono', monospace !important;
  text-transform: uppercase; letter-spacing: .1em;
}
[data-baseweb="tab-list"] {
  background: #F0EDE8; border: 1px solid rgba(0,0,0,0.08);
  border-radius: 12px; gap: 4px; padding: 5px;
}
[data-baseweb="tab"] {
  border-radius: 9px !important; color: #9C9690 !important;
  font-weight: 600; font-size: .8rem;
  font-family: 'Space Grotesk', sans-serif !important;
}
[aria-selected="true"] {
  background: #2D5A27 !important; color: #fff !important; font-weight: 700 !important;
}
.stButton > button {
  border-radius: 9px; border: 1px solid rgba(0,0,0,0.12);
  background: #fff; color: #1A1714; font-weight: 600;
  padding: .45rem .9rem; font-size: .82rem;
  font-family: 'Space Grotesk', sans-serif;
  transition: all .2s;
}
.stButton > button:hover {
  background: #2D5A27 !important; color: #fff !important;
  border-color: #2D5A27 !important; transform: translateY(-1px);
}
[data-baseweb="select"] > div, [data-testid="stTextInput"] input {
  background: #fff !important; border-color: rgba(0,0,0,0.12) !important;
  border-radius: 9px !important; color: #1A1714 !important;
  font-family: 'Space Grotesk', sans-serif !important;
}
[data-testid="stTextInput"] input:focus {
  border-color: #2D5A27 !important;
  box-shadow: 0 0 0 3px rgba(45,90,39,0.12) !important;
}
h1 { font-family: 'Space Grotesk', sans-serif !important; font-weight: 700 !important; color: #1A1714 !important; }
h2 { font-family: 'Space Grotesk', sans-serif !important; font-weight: 700 !important; color: #1A1714 !important; }
h3 { font-family: 'Space Grotesk', sans-serif !important; font-weight: 600 !important; color: #5C5751 !important; }
[data-testid="stExpander"] {
  border: 1px solid rgba(0,0,0,0.08) !important;
  border-radius: 12px !important; background: #fff !important;
}
[data-testid="stAlert"] { border-radius: 12px !important; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-thumb { background: rgba(0,0,0,0.15); border-radius: 99px; }

.card-box {
  background: #fff; border: 1px solid rgba(0,0,0,0.08);
  border-radius: 14px; padding: 20px 22px;
  transition: border-color .2s; margin-bottom: 12px;
}
.card-box:hover { border-color: rgba(45,90,39,0.25); }
.section-lbl {
  font-family: 'DM Mono', monospace; font-size: .6rem; font-weight: 500;
  color: #9C9690; letter-spacing: .15em; text-transform: uppercase; margin-bottom: 10px;
}
.insight-box {
  background: #F7F4EF; border: 1px solid rgba(0,0,0,0.06);
  border-radius: 10px; padding: 14px 16px; margin-bottom: 8px;
  display: flex; gap: 12px; align-items: flex-start;
}
.wx-card-main {
  background: linear-gradient(135deg,#2D5A27 0%,#3D7A35 100%);
  border-radius: 16px; padding: 22px 26px; color: #fff; margin-bottom: 14px;
  position: relative; overflow: hidden;
}
.wx-card-main::after {
  content:''; position:absolute; right:-40px; top:-40px;
  width:180px; height:180px; border-radius:50%;
  background:rgba(255,255,255,0.06); pointer-events:none;
}
.pulse-badge {
  display: inline-block; background: #2D5A27; color: #fff;
  border-radius: 20px; padding: 2px 10px; font-size: .62rem;
  font-family: 'DM Mono', monospace; letter-spacing: .08em;
  text-transform: uppercase; margin-left: 8px; vertical-align: middle;
}
.stat-pill {
  display: inline-block; background: #F0EDE8;
  border-radius: 8px; padding: 4px 10px;
  font-size: .7rem; font-family: 'DM Mono', monospace;
  color: #5C5751; margin: 2px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "logged_in": False, "user": "", "page": "Dashboard",
    "owm_key": _DEFAULT_OWM, "ant_key": _DEFAULT_ANT,
    "uploaded_df": None, "uploaded_name": "",
    "compare_list": [], "chat_history": [],
    "last_wx": None, "search_history": [],
    "ml_task": "regression",
    "dark_mode": False,
    "trained_models": {},
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def owm_key(): return st.session_state.owm_key or _DEFAULT_OWM
def ant_key(): return st.session_state.ant_key or _DEFAULT_ANT

def _icon(code): return ICON_MAP.get(code, "🌡️")

def _temp_color(t):
    if t <= 5:  return "#4BA3D4"
    if t <= 15: return "#5CAF52"
    if t <= 25: return "#E8A838"
    if t <= 35: return "#E05A48"
    return "#C13B2A"

def _wind_label(s):
    if s < 5:  return "Calm 🍃"
    if s < 20: return "Gentle 💨"
    if s < 40: return "Moderate 🌬️"
    return "Strong ⛈️"

def apply_plotly_theme(fig, h=None):
    fig.update_layout(
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family="'DM Mono', monospace", color="#5C5751", size=10),
        margin=dict(l=44, r=14, t=40, b=36),
        legend=dict(bgcolor="#F7F4EF", bordercolor="rgba(0,0,0,0.08)", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="rgba(0,0,0,0.05)", linecolor="rgba(0,0,0,0.08)", zerolinecolor="rgba(0,0,0,0.05)")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.05)", linecolor="rgba(0,0,0,0.08)", zerolinecolor="rgba(0,0,0,0.05)")
    if h: fig.update_layout(height=h)
    return fig

COLORS = ["#2D5A27","#E8A838","#C13B2A","#4BA3D4","#7B5EA7","#E05A48","#3D7A35","#1E4D6B"]

# ─────────────────────────────────────────────────────────────────────────────
# SAMPLE DATASETS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_sample_titanic():
    np.random.seed(42)
    n = 891
    survived = np.random.binomial(1, 0.38, n)
    pclass   = np.random.choice([1,2,3], n, p=[0.24,0.21,0.55])
    sex      = np.random.choice(["male","female"], n, p=[0.65,0.35])
    age      = np.where(np.random.rand(n)<0.2, np.nan,
                        np.clip(np.random.normal(29,14,n),1,80))
    fare     = np.where(pclass==1, np.random.lognormal(4.2,.6,n),
               np.where(pclass==2, np.random.lognormal(3.1,.5,n),
                        np.random.lognormal(2.1,.7,n)))
    fare     = np.clip(fare, 0, 512)
    embarked = np.random.choice(["S","C","Q",""], n, p=[0.72,0.19,0.086,0.004])
    sibsp    = np.random.choice([0,1,2,3,4,5], n, p=[0.68,0.23,0.05,0.02,0.01,0.01])
    parch    = np.random.choice([0,1,2,3], n, p=[0.76,0.13,0.09,0.02])
    survived = np.where((sex=="female") & (pclass==1), np.random.binomial(1,.97,n), survived)
    survived = np.where((sex=="male") & (pclass==3), np.random.binomial(1,.13,n), survived)
    df = pd.DataFrame({"PassengerId": range(1,n+1), "Survived": survived,
                       "Pclass": pclass, "Sex": sex, "Age": age,
                       "SibSp": sibsp, "Parch": parch, "Fare": np.round(fare,2),
                       "Embarked": embarked})
    return df

@st.cache_data(show_spinner=False)
def get_sample_sales():
    np.random.seed(99)
    n = 500
    cats = np.random.choice(["Electronics","Clothing","Home","Sports","Books"], n,
                             p=[0.25,0.30,0.20,0.15,0.10])
    regions = np.random.choice(["North","South","East","West","Central"], n)
    months  = np.random.choice(range(1,13), n)
    base    = {"Electronics":8000,"Clothing":3000,"Home":5000,"Sports":4000,"Books":1500}
    revenue = np.array([base[c]*np.random.lognormal(0,.3) for c in cats])
    discount= np.round(np.random.uniform(0,0.4,n),2)
    profit  = np.round(revenue*(0.25-discount+np.random.normal(0,.05,n)),2)
    qty     = np.random.randint(1,200,n)
    df = pd.DataFrame({"Month": months, "Region": regions, "Category": cats,
                       "Revenue": np.round(revenue,2), "Profit": profit,
                       "Quantity": qty, "Discount": discount,
                       "Year": np.random.choice([2022,2023,2024],n,p=[0.3,0.35,0.35])})
    return df

@st.cache_data(show_spinner=False)
def get_sample_weather():
    np.random.seed(42)
    rows = []
    for yr in range(2020,2025):
        for doy in range(1,366):
            dt   = datetime.date(yr,1,1) + datetime.timedelta(doy-1)
            base = 26 + 10*np.sin(2*np.pi*(doy-80)/365) + (yr-2020)*0.15
            t    = base + np.random.normal(0,1.5)
            hum  = max(20,min(100,60-12*np.sin(2*np.pi*(doy-80)/365)+np.random.normal(0,5)))
            pres = 1013 + 4*np.cos(2*np.pi*doy/365) + np.random.normal(0,2)
            wind = max(0,12+4*np.sin(2*np.pi*doy/90)+np.random.normal(0,3))
            cld  = max(0,min(100,40+20*np.sin(2*np.pi*(doy-150)/365)+np.random.normal(0,15)))
            mo   = dt.month
            seas = ["Winter","Winter","Spring","Spring","Spring","Summer",
                    "Summer","Summer","Autumn","Autumn","Autumn","Winter"][mo-1]
            rows.append(dict(Date=dt, Year=yr, Month=mo, Day_of_Year=doy,
                             Temperature=round(t,2), Humidity=round(hum,1),
                             Pressure=round(pres,1), Wind_Speed=round(wind,1),
                             Cloud_Cover=round(cld,1), Season=seas))
    df = pd.DataFrame(rows)
    q1,q3 = df.Temperature.quantile([.005,.995])
    return df[(df.Temperature>=q1)&(df.Temperature<=q3)].reset_index(drop=True)

@st.cache_data(show_spinner=False)
def get_sample_iris():
    np.random.seed(0)
    def make_class(mu_sl,mu_sw,mu_pl,mu_pw,n,name):
        return pd.DataFrame({
            "sepal_length":np.random.normal(mu_sl,.35,n),
            "sepal_width": np.random.normal(mu_sw,.38,n),
            "petal_length":np.random.normal(mu_pl,.35,n),
            "petal_width": np.random.normal(mu_pw,.2,n),
            "species":name,
        })
    df = pd.concat([
        make_class(5.01,3.44,1.46,0.24,50,"setosa"),
        make_class(5.94,2.77,4.26,1.33,50,"versicolor"),
        make_class(6.59,2.97,5.55,2.03,50,"virginica"),
    ], ignore_index=True)
    return df.round(2)

@st.cache_data(show_spinner=False)
def get_sample_housing():
    """Synthetic housing price dataset."""
    np.random.seed(7)
    n = 600
    bedrooms = np.random.choice([1,2,3,4,5], n, p=[0.08,0.22,0.38,0.24,0.08])
    bathrooms = np.clip(bedrooms - np.random.choice([0,1], n, p=[0.4,0.6]), 1, 5)
    sqft = np.round(np.random.normal(1800, 600, n)).clip(500, 5000)
    age  = np.random.randint(1, 80, n)
    garage = np.random.choice([0,1,2], n, p=[0.15,0.55,0.30])
    location = np.random.choice(["Urban","Suburban","Rural"], n, p=[0.35,0.45,0.20])
    loc_mult = {"Urban":1.3,"Suburban":1.0,"Rural":0.7}
    price = (sqft*150 + bedrooms*8000 + bathrooms*5000 - age*500
             + garage*12000 + np.random.normal(0,15000,n))
    price = np.round(price * np.array([loc_mult[l] for l in location])).clip(80000, 1200000)
    df = pd.DataFrame({"Bedrooms":bedrooms,"Bathrooms":bathrooms.astype(int),
                        "SqFt":sqft.astype(int),"Age_Years":age,"Garage_Spaces":garage,
                        "Location":location,"Price":price.astype(int)})
    return df

@st.cache_data(show_spinner=False)
def get_sample_stocks():
    """Synthetic stock price dataset."""
    np.random.seed(13)
    stocks = ["RELIANCE","TCS","HDFC","INFY","WIPRO","ICICI","SBI","BAJFINANCE"]
    rows = []
    for s in stocks:
        price = np.random.uniform(500, 3000)
        for i in range(252):
            dt = datetime.date(2024,1,1) + datetime.timedelta(i)
            change = np.random.normal(0.0003, 0.018)
            price = price * (1 + change)
            rows.append({"Stock":s,"Date":dt,"Close":round(price,2),
                         "Volume":int(np.random.uniform(1e5,5e6)),
                         "Market_Cap_Cr":round(price*np.random.uniform(1e4,5e4),0)})
    return pd.DataFrame(rows)

BUILTIN_DATASETS = {
    "🚢 Titanic — Survival Classification": get_sample_titanic,
    "🛍️ Sales Analytics — Revenue & Profit": get_sample_sales,
    "🌡️ Weather Dataset — 5-Year Temperature": get_sample_weather,
    "🌸 Iris — Flower Classification": get_sample_iris,
    "🏠 Housing Prices — Regression": get_sample_housing,
    "📈 NSE Stocks — Time Series": get_sample_stocks,
}

# ─────────────────────────────────────────────────────────────────────────────
# API HELPERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def fetch_weather(city, cc=""):
    q = f"{city},{cc}" if cc else city
    try:
        r = requests.get(OWM_CURR, params={"q":q,"appid":owm_key(),"units":"metric"}, timeout=8)
        return r.json() if r.status_code==200 else None
    except Exception: return None

@st.cache_data(ttl=600, show_spinner=False)
def fetch_forecast(city, cc=""):
    q = f"{city},{cc}" if cc else city
    try:
        r = requests.get(OWM_FORE, params={"q":q,"appid":owm_key(),"units":"metric","cnt":40}, timeout=8)
        return r.json() if r.status_code==200 else None
    except Exception: return None

# ─────────────────────────────────────────────────────────────────────────────
# AI CHATBOT
# ─────────────────────────────────────────────────────────────────────────────
def build_data_context():
    df = st.session_state.uploaded_df
    if df is None: return "No dataset loaded yet."
    s = f"Dataset: {st.session_state.uploaded_name} | Shape: {df.shape[0]} rows × {df.shape[1]} cols\n"
    s += f"Columns: {list(df.columns)}\n"
    s += f"Types:\n{df.dtypes.to_string()}\n"
    s += f"Numeric summary:\n{df.describe().round(2).to_string()}\n"
    s += f"Missing values: {df.isnull().sum().to_dict()}"
    return s

def build_wx_context():
    wx = st.session_state.last_wx
    if not wx: return "No live weather fetched yet."
    try:
        m  = wx["main"]; w = wx["wind"]; wth = wx["weather"][0]
        return (f"City: {wx.get('name')}, {wx.get('sys',{}).get('country')}\n"
                f"Temp: {m['temp']:.1f}°C (feels {m['feels_like']:.1f}°C)\n"
                f"Condition: {wth['description']}\n"
                f"Humidity: {m['humidity']}% | Pressure: {m['pressure']} hPa\n"
                f"Wind: {w.get('speed',0)*3.6:.0f} km/h | Cloud: {wx.get('clouds',{}).get('all',0)}%")
    except: return "Weather context unavailable."

def call_claude(messages):
    key = ant_key()
    if not key:
        return ("⚠️ **No Anthropic key set.**\nGo to **Settings** → paste your key.\n"
                "Get one free at https://console.anthropic.com/")
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        resp = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            system=(
                "You are DataPulse AI — a smart data analytics assistant. "
                "You help users explore datasets, interpret EDA results, build ML models, "
                "and understand weather data.\n\n"
                "DATASET CONTEXT:\n" + build_data_context() + "\n\n"
                "WEATHER CONTEXT:\n" + build_wx_context() + "\n\n"
                "Be concise, use markdown for structure. "
                "If asked non-data/non-weather questions, gently redirect."
            ),
            messages=messages,
        )
        return resp.content[0].text
    except ImportError:
        return "⚠️ `pip install anthropic` then restart the app."
    except Exception as e:
        return f"⚠️ API error: {e}"

def rule_based_reply(q, df):
    q = q.lower()
    if df is None: return None
    if any(x in q for x in ["shape","size","rows","columns","how many"]):
        return f"📊 The dataset has **{df.shape[0]:,} rows** and **{df.shape[1]} columns**."
    if any(x in q for x in ["missing","null","nan","empty"]):
        miss = df.isnull().sum()
        miss = miss[miss>0]
        if miss.empty: return "✅ No missing values found in the dataset."
        return "Missing values:\n" + "\n".join([f"- **{c}**: {v}" for c,v in miss.items()])
    if any(x in q for x in ["mean","average","median"]):
        num = df.select_dtypes(include=np.number)
        if num.empty: return "No numeric columns found."
        return "Numeric means:\n" + "\n".join([f"- **{c}**: {num[c].mean():.3f}" for c in num.columns])
    if any(x in q for x in ["column","feature","variable"]):
        return f"Columns ({df.shape[1]}): " + ", ".join(f"`{c}`" for c in df.columns)
    if any(x in q for x in ["duplicate"]):
        d = df.duplicated().sum()
        return f"🔍 Found **{d}** duplicate rows ({d/len(df)*100:.1f}%)."
    if any(x in q for x in ["describe","summary","statistics","stats"]):
        num = df.select_dtypes(include=np.number)
        if not num.empty:
            return f"Statistical summary:\n```\n{num.describe().round(2).to_string()}\n
