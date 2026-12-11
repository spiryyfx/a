"""Esegue l'analisi completa e scrive CSV, grafici e report in ./output"""
import itertools, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from engine import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)
base = Config()
log = []
def P(s=""):
    print(s); log.append(s)

# 1. atteso vs simulato --------------------------------------------------------
P("## 1. Valore atteso (analitico) vs Monte Carlo (seed=42)")
a = analytic_summary(base)
P(f"ATTESO  P(payout|funded)={a['p_payout_given_funded']:.4%}  P(payout/challenge)={a['p_payout_per_challenge']:.4%}  "
  f"EV/challenge=${a['ev_per_challenge']:.2f}  ROI={a['roi_expected']:.1%}  costo per funded=${a['cost_per_funded']:.2f}  "
  f"pass rate di pareggio={a['breakeven_pass_rate']:.2%}")
rows = []
for n in (1_000, 10_000, 100_000, 1_000_000):
    s = summarize(base, n); rows.append(s)
    P(f"MC n={n:>9,}: passed={s['passed']:>7,} completed={s['completed']:>7,} payouts=${s['payouts']:>11,.0f} "
      f"costs=${s['costs']:>10,.0f} net=${s['net_profit']:>10,.0f} ROI={s['roi']:.1%} x{s['capital_multiple']:.2f} "
      f"profittevoli={s['pct_accounts_profitable']:.1%}")
pd.DataFrame(rows).to_csv(f"{OUT}/01_monte_carlo.csv", index=False)

# 2. sensitivity pass rate -----------------------------------------------------
P("\n## 2. Sensitivity sul pass rate (n=200.000, analitico tra parentesi)")
rows = []
for pr in (.20, .25, .30, .33, .37, .40, .45, .50):
    c = base.with_(pass_rate=pr); s = summarize(c, 200_000); an = analytic_summary(c)
    s.update(pass_rate=pr, roi_analytic=an["roi_expected"]); rows.append(s)
    P(f"pass={pr:.0%}: ROI sim={s['roi']:+.1%} (atteso {an['roi_expected']:+.1%})  net/challenge=${s['net_profit']/s['n_challenges']:+.2f}")
sens = pd.DataFrame(rows); sens.to_csv(f"{OUT}/02_sensitivity_pass_rate.csv", index=False)

# 3. ottimizzazione funded -----------------------------------------------------
P("\n## 3. Griglia configurazioni funded (n=150.000 challenge ciascuna, pass 37%)")
rows = []
for days, rew, dd, pay, dtype in itertools.product((1, 2, 3, 4), (50, 100, 200), (1000, 2000), (500, 1000, 1500), ("static", "trailing")):
    c = base.with_(trades=default_trades(days, 2000, rew), funded_dd=dd, payout=pay,
                   payout_min_profit=pay, dd_type=dtype)
    s = summarize(c, 150_000)
    rows.append(dict(tail_days=days, tail_reward=rew, dd=dd, payout=pay, dd_type=dtype,
                     p_payout_per_funded=s["p_payout_per_funded"], roi=s["roi"], net_per_challenge=s["net_profit"] / s["n_challenges"]))
opt = pd.DataFrame(rows).sort_values("roi", ascending=False)
opt.to_csv(f"{OUT}/03_funded_grid.csv", index=False)
P(opt.head(8).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
P("... peggiori:"); P(opt.tail(3).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# 4. portafogli ----------------------------------------------------------------
P("\n## 4. Portafogli (20.000 portafogli per taglia)")
port = pd.DataFrame(portfolio_analysis(base)); port.to_csv(f"{OUT}/04_portfolio.csv", index=False)
P(port.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

# 5. stress test ---------------------------------------------------------------
P("\n## 5. Stress test (n=300.000)")
scen = {
    "Base": base,
    "WR reale -1pp su ogni trade": base.with_(wr_delta=-0.01),
    "WR reale -2pp su ogni trade": base.with_(wr_delta=-0.02),
    "Pass rate 25%": base.with_(pass_rate=.25),
    "Pass rate 20%": base.with_(pass_rate=.20),
    "Provider rifiuta 20% payout": base.with_(payout_reject_prob=.2),
    "Provider rifiuta 40% payout": base.with_(payout_reject_prob=.4),
    "Commissioni+slippage $10/trade": base.with_(cost_per_trade=10),
    "30% funded non utilizzabili": base.with_(unusable_prob=.3),
    "Combinato: WR-1pp, pass 30%, rifiuti 20%, $10/trade": base.with_(wr_delta=-.01, pass_rate=.30, payout_reject_prob=.2, cost_per_trade=10),
    "DD trailing (regola alternativa)": base.with_(dd_type="trailing"),
}
rows = []
for k, c in scen.items():
    s = summarize(c, 300_000); s["scenario"] = k; rows.append(s)
    P(f"{k:<55} ROI={s['roi']:+7.1%}  P(payout/funded)={s['p_payout_per_funded']:.2%}  net/challenge=${s['net_profit']/s['n_challenges']:+.2f}")
stress = pd.DataFrame(rows); stress.to_csv(f"{OUT}/05_stress.csv", index=False)

# 6. risk of ruin --------------------------------------------------------------
P("\n## 6. Risk of ruin (obiettivo: 10 payout; payout incassato subito)")
rows = []
for cap in (500, 1000, 2000, 3000):
    for name, c in (("Base", base), ("Stress combinato", scen["Combinato: WR-1pp, pass 30%, rifiuti 20%, $10/trade"])):
        r = risk_of_ruin(c, cap, 10); r["scenario"] = name; rows.append(r)
        P(f"capitale ${cap:>5} {name:<17} P(ruin)={r['p_ruin']:.1%}  (q={r['q']:.3%})")
pd.DataFrame(rows).to_csv(f"{OUT}/06_risk_of_ruin.csv", index=False)

# grafici ----------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
ax[0, 0].plot(sens.pass_rate * 100, sens.roi * 100, "o-", label="simulato"); ax[0, 0].plot(sens.pass_rate * 100, sens.roi_analytic * 100, "x--", label="atteso")
ax[0, 0].axhline(0, c="k", lw=.7); ax[0, 0].set(title="ROI atteso vs pass rate", xlabel="pass rate %", ylabel="ROI %"); ax[0, 0].legend()
pnl = simulate_accounts(base, 1_000_000, np.random.default_rng(1))["pnl"]
ax[0, 1].hist(pnl, bins=[-100, 0, 1000], rwidth=.8); ax[0, 1].set(title="P&L per singola challenge (1M)", xlabel="$")
for s_ in (1, 10, 100):
    rng = np.random.default_rng(3); d = simulate_accounts(base, s_ * 20000, rng)["pnl"].reshape(20000, s_).sum(1)
    ax[1, 0].hist(d, bins=60, alpha=.5, label=f"{s_} account", density=True)
ax[1, 0].set(title="Distribuzione P&L di portafoglio", xlabel="$ netto"); ax[1, 0].legend()
ax[1, 1].plot(port.portfolio_size, port.p_loss * 100, "o-"); ax[1, 1].set(xscale="log", title="Probabilità di perdita complessiva", xlabel="# account", ylabel="%")
plt.tight_layout(); plt.savefig(f"{OUT}/charts.png", dpi=110)

open(f"{OUT}/report.md", "w").write(
    "# Report statistico — modello Prop Firm senza hedging\n\n"
    "> Risultati SIMULATI sotto ipotesi dell'utente. Non sono profitti garantiti.\n\n"
    "```\n" + "\n".join(log) + "\n```\n")
