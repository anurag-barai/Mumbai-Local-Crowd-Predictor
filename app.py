"""Mumbai Local Crowd Predictor - Streamlit web app.
Run:  pip install streamlit scikit-learn pandas joblib
      streamlit run app.py
Needs crowd_model.joblib (created by running the notebook) in the same folder."""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

STATIONS = ["Churchgate", "Marine Lines", "Grant Road", "Mumbai Central", "Dadar", "Bandra",
            "Andheri", "Goregaon", "Borivali", "Bhayandar", "Vasai Road", "Virar"]
UP, DOWN = "Up (to Churchgate)", "Down (to Virar)"
HOLIDAYS = pd.to_datetime(["2026-08-15", "2026-08-28", "2026-09-14", "2026-10-02", "2026-10-20"])
STAIR_COACH = np.random.default_rng(7).integers(3, 10, size=len(STATIONS))   # assumed staircase coach

@st.cache_resource
def load_model():
    return joblib.load("crowd_model.joblib")

def level(p):
    return "Low" if p < 50 else "Medium" if p <= 100 else "High"

def predict_day(model, station, direction, date, rain):
    d = pd.Timestamp(date); dow = d.dayofweek; hol = int(d in HOLIDAYS)
    mins = np.arange(5 * 60, 24 * 60, 30)
    X = pd.DataFrame({"station_idx": STATIONS.index(station), "direction_code": int(direction == DOWN),
                      "time_min": mins, "day_of_week": dow, "is_weekend": int(dow >= 5 or hol),
                      "is_holiday": hol, "rain_mm_hr": rain})
    out = pd.DataFrame({"time": [f"{m // 60:02d}:{m % 60:02d}" for m in mins],
                        "occupancy_pct": np.clip(model.predict(X), 0, None).round(0)})
    out["crowd_level"] = out.occupancy_pct.apply(level)
    return out

def coach_loads(station, occ):
    w = np.exp(-0.5 * ((np.arange(1, 13) - STAIR_COACH[STATIONS.index(station)]) / 2.2) ** 2) + 0.25
    return occ * w / w.mean()

st.set_page_config(page_title="Mumbai Local Crowd Predictor", page_icon="🚆", layout="wide")
st.title("🚆 Mumbai Local Crowd Predictor")
st.caption("Western Line (Churchgate to Virar). Predictions come from an ML model trained on simulated data. Demo only, not official railway data.")

model = load_model()
c1, c2, c3, c4 = st.columns(4)
station = c1.selectbox("Station", STATIONS, index=STATIONS.index("Andheri"))
direction = c2.selectbox("Direction", [UP, DOWN])
date = c3.date_input("Travel date", value=pd.Timestamp("2026-12-14"))
rain = c4.select_slider("Rain", options=[0, 2, 6, 12], value=0,
                        format_func=lambda x: {0: "None", 2: "Light", 6: "Moderate", 12: "Heavy"}[x])

if (direction == UP and station == "Churchgate") or (direction == DOWN and station == "Virar"):
    st.warning("This is the last station in this direction. Please pick another station or direction.")
    st.stop()

day = predict_day(model, station, direction, date, rain)
t1, t2 = st.columns(2)
want = t1.time_input("Your preferred time", value=pd.Timestamp("2026-01-01 09:00").time(), step=1800)
flex = t2.slider("I can shift my travel by (minutes)", 0, 180, 60, step=30)
mins = want.hour * 60 + want.minute
day["m"] = day.time.str[:2].astype(int) * 60 + day.time.str[3:].astype(int)
near = day[(day.m >= mins - flex) & (day.m <= mins + flex)]
now = day.iloc[(day.m - mins).abs().argsort().iloc[0]]
best = near.loc[near.occupancy_pct.idxmin()]

m1, m2, m3 = st.columns(3)
m1.metric("Crowd at your time", f"{now.occupancy_pct:.0f}%", now.crowd_level)
m2.metric("Least crowded slot in your window", best.time, f"{best.occupancy_pct:.0f}% ({best.crowd_level})", delta_color="off")
m3.metric("Crowd reduction by shifting", f"{max(now.occupancy_pct - best.occupancy_pct, 0):.0f} points")
st.caption("Occupancy 100% = rated capacity of a 12-car rake. Low < 50%, Medium 50-100%, High > 100% (standing / overcrowded).")

st.subheader("Predicted crowd through the day")
st.line_chart(day.set_index("time")["occupancy_pct"])

st.subheader(f"Which coach to board at {station} ({now.time})")
cl = coach_loads(station, now.occupancy_pct)
st.bar_chart(pd.DataFrame({"Coach": range(1, 13), "Relative crowd %": cl.round(0)}).set_index("Coach"))
st.info(f"Least crowded coach: **{int(np.argmin(cl)) + 1}**. Most crowded: **{int(np.argmax(cl)) + 1}** (assumed from staircase positions, rule-based).")
