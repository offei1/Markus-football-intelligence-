
import streamlit as st

st.set_page_config(page_title="Sports Betting EV & Kelly Calculator", layout="centered")
st.title("Sports Betting EV & Kelly Calculator")
st.caption("For probability, bankroll math, and edge analysis.")

col1, col2 = st.columns(2)

with col1:
    decimal_odds = st.number_input("Decimal Odds", min_value=1.01, value=2.10, step=0.05)
    model_prob_pct = st.slider("Your Estimated Win Prob (%)", min_value=1.0, max_value=99.0, value=52.0, step=0.5)

with col2:
    bankroll = st.number_input("Bankroll ($)", min_value=1.0, value=1000.0, step=50.0)
    kelly_fraction = st.selectbox("Kelly Fraction", options=[0.25, 0.5, 1.0], index=1, format_func=lambda x: f"{int(x*100)}% Kelly")

p = model_prob_pct / 100.0
q = 1.0 - p
implied_prob = 1.0 / decimal_odds
b = decimal_odds - 1.0

# Expected Value per $1 wagered
ev_per_dollar = (p * b) - q
ev_pct = ev_per_dollar * 100.0

# Full Kelly fraction: (b*p - q) / b
full_kelly = max(0.0, (b * p - q) / b)
recommended_stake = bankroll * full_kelly * kelly_fraction

st.divider()

m1, m2, m3 = st.columns(3)
m1.metric("Implied Prob", f"{implied_prob * 100:.1f}%")
m2.metric("Expected Value", f"{ev_pct:+.2f}%", delta=f"${ev_per_dollar * recommended_stake:+.2f} on stake")
m3.metric("Suggested Stake", f"${recommended_stake:.2f}")

if ev_per_dollar > 0:
    st.success(f"+EV play: Your estimated win probability ({model_prob_pct:.1f}%) beats the implied odds ({implied_prob * 100:.1f}%).")
else:
    st.warning("No +EV edge at these inputs. Suggested stake is $0.00.")
