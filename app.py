"""Dashboard interattiva.  Uso:  pip install streamlit pandas numpy matplotlib && streamlit run app.py"""
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from engine import *

st.set_page_config(page_title="Prop Firm — modello quantitativo", layout="wide")
st.title("Modello quantitativo Prop Firm (senza hedging)")
st.warning("Risultati simulati sotto IPOTESI dell'utente. Non sono profitti garantiti. "
           "DD funded, eleggibilità payout e WR reali vanno verificati col provider.")

sb = st.sidebar
sb.header("Ipotesi challenge")
price = sb.number_input("Prezzo challenge $", 1.0, 1000.0, 67.0)
pr = sb.slider("Pass rate", 0.05, 0.80, 0.37, 0.01)
sb.header("Regole funded (da confermare)")
dd = sb.number_input("Drawdown funded $", 100.0, 10000.0, 1000.0, 100.0)
dtype = sb.selectbox("Tipo DD", ["static", "trailing"])
payout = sb.number_input("Payout $", 100.0, 10000.0, 1000.0, 100.0)
min_profit = sb.number_input("Profitto minimo per payout $", 0.0, 10000.0, 1000.0, 100.0)
days = sb.slider("Giornate dopo il Day 1", 0, 8, 4)
t_risk = sb.number_input("Risk giorni successivi $", 100.0, 10000.0, 2000.0, 100.0)
t_rew = sb.number_input("Reward giorni successivi $", 10.0, 5000.0, 100.0, 10.0)
sb.header("Stress")
wr_delta = sb.slider("Delta WR (pp)", -5.0, 2.0, 0.0, 0.5) / 100
cost_tr = sb.number_input("Commissioni+slippage $/trade", 0.0, 100.0, 0.0)
rej = sb.slider("Payout rifiutati", 0.0, 0.8, 0.0, 0.05)
unus = sb.slider("Funded non utilizzabili", 0.0, 0.8, 0.0, 0.05)
sb.header("Simulazione")
n = sb.select_slider("N. account", [1_000, 10_000, 100_000, 1_000_000], 100_000)
seed = int(sb.number_input("Seed", 0, 10**9, 42))

cfg = Config(challenge_price=price, pass_rate=pr, trades=default_trades(days, t_risk, t_rew),
             funded_dd=dd, dd_type=dtype, payout=payout, payout_min_profit=min_profit,
             wr_delta=wr_delta, cost_per_trade=cost_tr, payout_reject_prob=rej,
             unusable_prob=unus, seed=seed)

tab1, tab2, tab3, tab4 = st.tabs(["Atteso vs simulato", "Sensitivity", "Portafoglio", "Risk of ruin"])
with tab1:
    a, s = analytic_summary(cfg), summarize(cfg, n)
    c1, c2 = st.columns(2)
    c1.subheader("Atteso (analitico)"); c1.json({k: round(v, 4) for k, v in a.items()})
    c2.subheader("Simulato"); c2.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    st.caption("L'atteso analitico vale per la regola 'payout = tutti i trade vinti'; con altre regole fare fede alla MC.")
    pnl = simulate_accounts(cfg, n, np.random.default_rng(seed))["pnl"]
    fig, ax = plt.subplots(); ax.hist(pnl, bins=[-cfg.challenge_price - 1, 0, payout]); ax.set_title("P&L per challenge"); st.pyplot(fig)
    st.download_button("Scarica riepilogo CSV", pd.DataFrame([s]).to_csv(index=False), "riepilogo.csv")
with tab2:
    rows = [dict(pass_rate=p, **summarize(cfg.with_(pass_rate=p), min(n, 200_000))) for p in (.2, .25, .3, .33, .37, .4, .45, .5)]
    df = pd.DataFrame(rows)[["pass_rate", "roi", "capital_multiple", "net_profit", "pct_accounts_profitable"]]
    st.dataframe(df); st.line_chart(df.set_index("pass_rate")["roi"])
    st.download_button("Scarica CSV", df.to_csv(index=False), "sensitivity.csv")
with tab3:
    df = pd.DataFrame(portfolio_analysis(cfg, n_portfolios=10_000)); st.dataframe(df)
    st.line_chart(df.set_index("portfolio_size")["p_loss"])
with tab4:
    cap = st.number_input("Capitale disponibile $", 100.0, 100000.0, 2000.0, 100.0)
    tgt = st.number_input("Payout desiderati", 1, 100, 10)
    r = risk_of_ruin(cfg, cap, int(tgt)); st.metric("Probabilità di rovina", f"{r['p_ruin']:.1%}"); st.json(r)
