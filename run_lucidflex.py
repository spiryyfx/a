import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lucidflex_sim import LFConfig, simulate, summarize

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)
log = []
def P(s=""):
    print(s); log.append(s)

base = LFConfig()
P("## Modello 0.7R su LucidFlex 25k — verifica rapida dei numeri a mano")
p07 = 1/1.7
P(f"WR di pareggio per un trade a 0,7R: {p07:.4%}")
P(f"P(sopravvivere al giorno bootstrap, 2 trade 0,7R consecutivi) = {p07**2:.4%}")
P(f"Buffer VERO dopo il bootstrap (+1.890 di profitto, floor bloccato a +100): {1890-100:,.0f}$  "
  f"(con margine di sicurezza $100: {1890-100-100:,.0f}$)  — non 1.890$ come nello schema originale\n")

P("## 1. Monte Carlo (margine di sicurezza $100, costo challenge $67 — placeholder, verificare il prezzo reale)")
rows = []
for n in (10_000, 100_000, 1_000_000):
    s = summarize(base, n)
    rows.append(s)
    P(f"n={n:>9,}: >=1 payout={s['p_at_least_1_payout']:.2%}  >=2={s['p_at_least_2_payout']:.2%}  "
      f">=3={s['p_at_least_3_payout']:.2%}  >=4={s['p_at_least_4_payout']:.2%}  5/5(graduated)={s['p_graduated_5']:.2%}  "
      f"prelievo medio=${s['mean_withdrawn']:,.0f}  mediana=${s['median_withdrawn']:,.0f}  "
      f"EV/challenge=${s['ev_per_challenge']:+.2f}  P(net>0)={s['p_net_positive']:.2%}")
pd.DataFrame(rows).to_csv(f"{OUT}/07_lucidflex_montecarlo.csv", index=False)

P("\n## 2. Sensitivity sul margine di sicurezza (n=300.000)")
rows2 = []
for m in (0, 50, 100, 150, 200):
    c = LFConfig(safety_margin=m)
    s = summarize(c, 300_000); s["safety_margin"] = m; rows2.append(s)
    P(f"margine ${m:>3}: >=1 payout={s['p_at_least_1_payout']:.2%}  5/5={s['p_graduated_5']:.2%}  "
      f"EV/challenge=${s['ev_per_challenge']:+.2f}")
pd.DataFrame(rows2).to_csv(f"{OUT}/08_lucidflex_margin_sensitivity.csv", index=False)

P("\n## 3. Distribuzione dettagliata dei payout (n=500.000)")
r = simulate(base, 500_000)
dist = pd.Series(r["payout_count"]).value_counts(normalize=True).sort_index()
P(dist.to_string())
dist.to_csv(f"{OUT}/09_lucidflex_payout_distribution.csv")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].bar(dist.index, dist.values * 100)
ax[0].set(title="Distribuzione del numero di payout ottenuti", xlabel="# payout", ylabel="% account")
w = r["withdrawn"]
ax[1].hist(w, bins=40)
ax[1].axvline(base.challenge_cost, color="r", ls="--", lw=1, label=f"costo challenge ${base.challenge_cost:.0f}")
ax[1].set(title="Totale prelevato per account", xlabel="$"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/lucidflex_charts.png", dpi=110)

open(f"{OUT}/lucidflex_report.md", "w").write(
    "# Report — simulazione LucidFlex 25k, modello 0,7R\n\n"
    "> Risultati SIMULATI sotto le ipotesi indicate. Verificare prezzo challenge e regole aggiornate su Lucid.\n\n"
    "```\n" + "\n".join(log) + "\n```\n")
