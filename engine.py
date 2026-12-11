"""Motore quantitativo Prop Firm senza hedging.

Separazione dei livelli:
  - IPOTESI utente        -> Config (tutto modificabile, nulla hardcoded)
  - REGOLE della prop firm -> Config.dd_*, payout_*  (da confermare con il provider!)
  - ATTESO matematico      -> analytic_*()
  - SIMULATO               -> simulate_*()
I risultati simulati NON sono profitti garantiti.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np


@dataclass(frozen=True)
class Trade:
    risk: float
    reward: float
    wr: float | None = None          # None -> usa il WR break-even (EV = 0)
    only_if_prev_win: bool = False   # es. 2a operazione del Day 1

    @property
    def wr_breakeven(self) -> float:
        return self.risk / (self.risk + self.reward)

    def wr_eff(self, wr_delta: float = 0.0) -> float:
        base = self.wr_breakeven if self.wr is None else self.wr
        return float(np.clip(base + wr_delta, 0.0, 1.0))

    @property
    def ev(self) -> float:
        w = self.wr_eff()
        return w * self.reward - (1 - w) * self.risk


def default_trades(tail_days=4, tail_risk=2000, tail_reward=100):
    return (
        Trade(1000, 1000),
        Trade(2000, 1000, only_if_prev_win=True),
        *[Trade(tail_risk, tail_reward) for _ in range(tail_days)],
    )


@dataclass(frozen=True)
class Config:
    # --- challenge (ipotesi) ---
    challenge_price: float = 67.0
    pass_rate: float = 0.37
    # --- funded (REGOLE DA CONFERMARE) ---
    trades: tuple = field(default_factory=default_trades)
    funded_dd: float = 1000.0
    dd_type: str = "static"          # "static" (da saldo iniziale) | "trailing" (dal picco)
    breach_inclusive: bool = True    # perdita == DD => violazione
    payout: float = 1000.0
    payout_min_profit: float = 1000.0  # profitto minimo a fine percorso per l'eleggibilità
    # --- stress / altri costi ---
    wr_delta: float = 0.0            # spostamento additivo del WR reale vs stimato
    cost_per_trade: float = 0.0      # commissioni+slippage ($ per trade eseguito)
    payout_reject_prob: float = 0.0  # il provider rifiuta il payout
    unusable_prob: float = 0.0       # account funded non utilizzabili in parallelo
    other_costs_per_challenge: float = 0.0
    seed: int | None = 42

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


# ------------------------------------------------------------------ simulazione
def simulate_funded(cfg: Config, n: int, rng: np.random.Generator) -> dict:
    """Simula n account funded. Ritorna array per account."""
    bal = np.zeros(n)
    peak = np.zeros(n)
    alive = np.ones(n, bool)
    prev_win = np.ones(n, bool)
    executed = np.zeros(n, int)
    for t in cfg.trades:
        active = alive & (prev_win if t.only_if_prev_win else True)
        win = rng.random(n) < t.wr_eff(cfg.wr_delta)
        pnl = np.where(win, t.reward, -t.risk) - cfg.cost_per_trade
        bal = np.where(active, bal + pnl, bal)
        executed += active
        peak = np.where(active, np.maximum(peak, bal), peak)
        floor = (-cfg.funded_dd) if cfg.dd_type == "static" else (peak - cfg.funded_dd)
        breach = (bal <= floor) if cfg.breach_inclusive else (bal < floor)
        alive &= ~(active & breach)
        prev_win = np.where(active, win, prev_win)
    eligible = alive & (bal >= cfg.payout_min_profit)
    usable = rng.random(n) >= cfg.unusable_prob
    accepted = rng.random(n) >= cfg.payout_reject_prob
    paid = eligible & usable & accepted
    return dict(balance=bal, alive=alive, eligible=eligible, paid=paid, executed=executed)


def simulate_accounts(cfg: Config, n: int, rng: np.random.Generator | None = None):
    """n challenge acquistate -> P&L netto per ciascuna (payout - costi)."""
    rng = rng or np.random.default_rng(cfg.seed)
    passed = rng.random(n) < cfg.pass_rate
    n_f = int(passed.sum())
    f = simulate_funded(cfg, n_f, rng)
    paid = np.zeros(n, bool)
    paid[np.flatnonzero(passed)] = f["paid"]
    alive_f = np.zeros(n, bool)
    alive_f[np.flatnonzero(passed)] = f["alive"]
    cost = cfg.challenge_price + cfg.other_costs_per_challenge
    pnl = paid * cfg.payout - cost
    return dict(passed=passed, paid=paid, funded_survived=alive_f, pnl=pnl, cost=cost)


def summarize(cfg: Config, n: int, rng=None) -> dict:
    r = simulate_accounts(cfg, n, rng)
    n_pass, n_paid = int(r["passed"].sum()), int(r["paid"].sum())
    capital = n * r["cost"]
    payouts = n_paid * cfg.payout
    net = payouts - capital
    return dict(
        n_challenges=n, passed=n_pass, failed=n - n_pass,
        funded_violated=n_pass - int(r["funded_survived"].sum()),
        completed=n_paid, payouts=payouts, costs=capital, net_profit=net,
        roi=net / capital, capital_multiple=(capital + net) / capital,
        pct_accounts_profitable=float((r["pnl"] > 0).mean()),
        p_payout_per_funded=n_paid / max(n_pass, 1),
        p_payout_per_challenge=n_paid / n,
    )


# ------------------------------------------------------------------ analitico
def analytic_p_payout_given_funded(cfg: Config) -> float:
    """Valido SOLO per la regola 'payout = tutti i trade vinti' con costi=0 e DD non
    raggiungibile prima dell'ultimo trade (caso base). Usato come controllo della MC."""
    p = 1.0
    for t in cfg.trades:
        p *= t.wr_eff(cfg.wr_delta)
    return p * (1 - cfg.unusable_prob) * (1 - cfg.payout_reject_prob)


def analytic_summary(cfg: Config) -> dict:
    pf = analytic_p_payout_given_funded(cfg)
    q = cfg.pass_rate * pf
    cost = cfg.challenge_price + cfg.other_costs_per_challenge
    ev = q * cfg.payout - cost
    return dict(p_payout_given_funded=pf, p_payout_per_challenge=q,
                cost_per_funded=cost / cfg.pass_rate,
                ev_per_challenge=ev, roi_expected=ev / cost,
                breakeven_pass_rate=cost / (pf * cfg.payout) if pf > 0 else float("inf"))


# ------------------------------------------------------------------ portafogli
def portfolio_analysis(cfg: Config, sizes=(1, 5, 10, 25, 50, 100), n_portfolios=20000):
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for s in sizes:
        pnl = simulate_accounts(cfg, s * n_portfolios, rng)["pnl"].reshape(n_portfolios, s).sum(1)
        n_pay = (pnl + s * (cfg.challenge_price + cfg.other_costs_per_challenge)) / cfg.payout
        rows.append(dict(portfolio_size=s, p_loss=float((pnl < 0).mean()),
                         mean_net=pnl.mean(), median_net=float(np.median(pnl)),
                         p5_net=float(np.percentile(pnl, 5)), p95_net=float(np.percentile(pnl, 95)),
                         mean_payouts=float(n_pay.mean()), p_zero_payouts=float((n_pay < 0.5).mean())))
    return rows


# ------------------------------------------------------------------ risk of ruin
def risk_of_ruin(cfg: Config, capital: float, target_payouts: int,
                 n_paths=5000, horizon=1500, q: float | None = None):
    """Si comprano challenge in sequenza (1 alla volta, payout incassato subito).
    Ruina = capitale < prezzo della prossima challenge prima di aver incassato
    target_payouts payout. q = P(payout per challenge) stimata via MC se non data."""
    cost = cfg.challenge_price + cfg.other_costs_per_challenge
    rng = np.random.default_rng(cfg.seed)
    if q is None:
        q = summarize(cfg, 400_000, rng)["p_payout_per_challenge"]
    wins = rng.random((n_paths, horizon)) < q
    cumw = np.cumsum(wins, axis=1)
    t = np.arange(horizon)
    cap_before = capital - cost * t + cfg.payout * (cumw - wins)  # prima dell'acquisto t
    done = cumw >= target_payouts
    first_done = np.where(done.any(1), done.argmax(1), horizon)
    broke = cap_before < cost
    first_broke = np.where(broke.any(1), broke.argmax(1), horizon + 1)
    ruin = first_broke <= first_done
    return dict(capital=capital, target_payouts=target_payouts, q=q,
                p_ruin=float(ruin.mean()), unresolved=float(((~done.any(1)) & (~broke.any(1))).mean()))
