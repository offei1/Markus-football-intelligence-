
import streamlit as st
import pandas as pd
import math

st.set_page_config(
    page_title="Markus Football Intelligence",
    page_icon="⚽",
    layout="centered"
)

st.title("⚽ MARKUS FOOTBALL INTELLIGENCE")
st.caption("MFI — Balanced Football Prediction System")
st.divider()

@st.cache_data
def load_data():
    d = pd.read_csv("matches.csv")
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    return d.dropna(subset=[
        "date", "home_team", "away_team",
        "home_goals", "away_goals"
    ]).sort_values("date")

def weighted_average(values, half_life=8):
    values = list(values)
    if not values:
        return None
    ages = range(len(values)-1, -1, -1)
    weights = [0.5**(age/half_life) for age in ages]
    return sum(v*w for v,w in zip(values,weights))/sum(weights)

def build_stats(d):
    avg_h = d.home_goals.mean()
    avg_a = d.away_goals.mean()
    league = (avg_h + avg_a)/2
    stats = {}

    for team in set(d.home_team) | set(d.away_team):
        home = d[d.home_team == team]
        away = d[d.away_team == team]

        def strength(rate, average, games):
            if rate is None or average <= 0:
                return 1.0
            r = games/(games+5)
            return 1+r*(rate/average-1)

        ha = weighted_average(home.home_goals)
        hd = weighted_average(home.away_goals)
        aa = weighted_average(away.away_goals)
        ad = weighted_average(away.home_goals)

        recent = d[
            (d.home_team == team) | (d.away_team == team)
        ].tail(5)

        scored, conceded = [], []
        for _, m in recent.iterrows():
            if m.home_team == team:
                scored.append(m.home_goals)
                conceded.append(m.away_goals)
            else:
                scored.append(m.away_goals)
                conceded.append(m.home_goals)

        rs = weighted_average(scored)
        rc = weighted_average(conceded)

        af = 1.0 if rs is None else max(0.75,min(1.25,0.75+0.25*rs/league))
        df = 1.0 if rc is None else max(0.75,min(1.25,0.75+0.25*rc/league))

        stats[team] = {
            "HA":strength(ha,avg_h,len(home)),
            "HD":strength(hd,avg_a,len(home)),
            "AA":strength(aa,avg_a,len(away)),
            "AD":strength(ad,avg_h,len(away)),
            "AF":af, "DF":df
        }

    return stats, avg_h, avg_a

def poisson(lam, goals):
    return math.exp(-lam)*lam**goals/math.factorial(goals)

def predict(d, home, away):
    stats, avg_h, avg_a = build_stats(d)
    h, a = stats[home], stats[away]

    xh = avg_h*h["HA"]*a["AD"]*h["AF"]*a["DF"]
    xa = avg_a*a["AA"]*h["HD"]*a["AF"]*h["DF"]

    xh = max(0.1,min(xh,5))
    xa = max(0.1,min(xa,5))

    p = [0.0,0.0,0.0]
    for hg in range(11):
        for ag in range(11):
            value = poisson(xh,hg)*poisson(xa,ag)
            p[0 if hg>ag else 1 if hg==ag else 2] += value

    total = sum(p)
    p = [v/total for v in p]

    # Frozen MFI calibration
    p = [max(v,1e-12)**(1/1.2) for v in p]
    total = sum(p)
    p = [v/total for v in p]

    return p,xh,xa

try:
    data = load_data()
    teams = sorted(set(data.home_team)|set(data.away_team))

    st.success(f"Database loaded: {len(data)} matches | {len(teams)} teams")

    home = st.selectbox("Select home team",teams)
    away_options = [t for t in teams if t != home]
    away = st.selectbox("Select away team",away_options)

    if st.button("ANALYSE MATCH", use_container_width=True):
        probabilities,xh,xa = predict(data,home,away)

        names = ["HOME WIN","DRAW","AWAY WIN"]
        prediction = names[probabilities.index(max(probabilities))]

        st.divider()
        st.subheader(f"{home} vs {away}")
        st.metric("Expected goals",f"{xh:.2f} - {xa:.2f}")

        c1,c2,c3 = st.columns(3)
        c1.metric("Home win",f"{probabilities[0]*100:.1f}%")
        c2.metric("Draw",f"{probabilities[1]*100:.1f}%")
        c3.metric("Away win",f"{probabilities[2]*100:.1f}%")

        st.subheader("MFI model prediction")
        st.header(prediction)

        ordered = sorted(probabilities,reverse=True)
        gap = ordered[0]-ordered[1]

        if ordered[0]>=0.55 and gap>=0.15:
            st.info("Strong model lean")
        elif ordered[0]>=0.43 and gap>=0.08:
            st.info("Moderate model lean")
        else:
            st.warning("Uncertain / balanced match")

        st.caption("Experimental model. Probabilities are estimates, not guarantees.")

    st.divider()
    st.caption("© Markus Football Intelligence | MFI")

except Exception as e:
    st.error(f"Database error: {e}")
