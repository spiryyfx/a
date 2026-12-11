"""Simulazione Monte Carlo del modello 0.7R su Lucid Trading LucidFlex 25k (funded),
con le regole REALI del broker (fonte: support.lucidtrading.com, dicembre 2026):

- EOD trailing drawdown: MLL $1.000, trail fino a $26.100 di saldo, poi si blocca
  a $25.100 (= +$100 sopra il saldo iniziale). In termini di PROFITTO:
      floor(peak) = min(peak - 1000, 100)
  Toccare esattamente il floor = violazione del conto.
- Una richiesta di payout forza subito il blocco del floor a +100 (anche se il
  conto non aveva ancora superato la soglia di $26.100 naturalmente).
- Payout: serve profitto positivo e ALMENO 5 giorni separati con profitto >= il
  minimo giornaliero ($100 per il 25k) nel ciclo corrente; il contatore dei
  giorni si azzera a ogni payout approvato (il PROFITTO totale no, resta).
  Importo massimo richiedibile: 50% del profitto totale, tetto $1.000, minimo
  di richiesta $500.
- Massimo 5 payout per conto, poi il conto passa a "Live" (regole diverse, non
  modellate qui: la simulazione si ferma a "graduated").

Giorno "bootstrap" (solo il Day 1 del primissimo ciclo, risk massimo ogni volta):
  trade 1: risk $1.000, reward 700 (0,7R)
  trade 2 (solo se trade 1 vince): risk = 1.000+700 = 1.700, reward 0,7R = 1.190
  Se uno dei due perde: EOD = -1.000 = floor esatto = violazione.
  Se vincono entrambi: +1.890.

Giorni "flat" (tutti gli altri): un solo trade al giorno, risk = dimensionato
sul buffer realmente disponibile fino al floor REALE, meno un margine di
sicurezza (default $100, per non toccare il floor esatto), reward fisso = il
minimo giornaliero richiesto per il payout ($100). WR di pareggio ricalcolato
ogni giorno in base al buffer reale (cala quando il buffer si riduce).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LFConfig:
    start_balance: float = 25_000.0
    mll: float = 1_000.0                    # Max Loss Limit (EOD trailing)
    trail_threshold_profit: float = 1_100.0  # 26.100 - 25.000: oltre qui il floor si blocca
    lock_floor_profit: float = 100.0         # 25.100 - 25.000: floor bloccato (+100 sul saldo iniziale)
    day1_rr: float = 0.7
    day1_base_risk: float = 1_000.0
    flat_daily_target: float = 100.0         # reward/giorno = minimo qualificante payout (25k)
    safety_margin: float = 100.0             # cuscinetto sotto il floor reale nei giorni "flat"
    payout_pct: float = 0.5
    payout_cap: float = 1_000.0
    payout_min_request: float = 500.0
    max_payouts: int = 5
    max_days: int = 80
    challenge_cost: float = 67.0             # placeholder: verificare il prezzo reale al checkout
    seed: int | None = 42


def floor_profit(cfg: LFConfig, peak):
    return np.minimum(peak - cfg.mll, cfg.lock_floor_profit)


def simulate(cfg: LFConfig, n: int, rng=None) -> dict:
    rng = rng or np.random.default_rng(cfg.seed)
    profit = np.zeros(n)
    peak = np.zeros(n)
    alive = np.ones(n, bool)
    graduated = np.zeros(n, bool)
    payout_count = np.zeros(n, int)
    cday = np.zeros(n, int)
    withdrawn = np.zeros(n)
    days_used = np.zeros(n, int)

    p07 = 1.0 / (1.0 + cfg.day1_rr)  # 1/1.7 = 58.82%

    for _ in range(cfg.max_days):
        active = alive & ~graduated
        if not active.any():
            break
        bootstrap = active & (payout_count == 0) & (cday == 0)
        flat = active & ~bootstrap

        day_pnl = np.zeros(n)

        if bootstrap.any():
            win1 = rng.random(n) < p07
            win2 = rng.random(n) < p07
            r1, rw1 = cfg.day1_base_risk, cfg.day1_rr * cfg.day1_base_risk
            r2 = r1 + rw1
            rw2 = cfg.day1_rr * r2
            pnl_b = np.where(win1, rw1 + np.where(win2, rw2, -r2), -r1)
            day_pnl = np.where(bootstrap, pnl_b, day_pnl)

        if flat.any():
            floor_now = floor_profit(cfg, peak)
            buffer = profit - floor_now - cfg.safety_margin
            risk = np.maximum(buffer, 1.0)
            wr = risk / (risk + cfg.flat_daily_target)
            win = rng.random(n) < wr
            pnl_f = np.where(win, cfg.flat_daily_target, -risk)
            day_pnl = np.where(flat, pnl_f, day_pnl)

        new_profit = profit + day_pnl
        day_loss = active & (day_pnl < 0)

        peak = np.where(active, np.maximum(peak, new_profit), peak)
        profit = np.where(active, new_profit, profit)
        days_used = np.where(active, days_used + 1, days_used)
        alive &= ~day_loss
        cday = np.where(active & ~day_loss, cday + 1, cday)

        ready = alive & ~graduated & (cday >= 5)
        if ready.any():
            amt = np.minimum(cfg.payout_pct * profit, cfg.payout_cap)
            do_pay = ready & (amt >= cfg.payout_min_request)
            withdrawn = np.where(do_pay, withdrawn + amt, withdrawn)
            profit = np.where(do_pay, profit - amt, profit)
            payout_count = np.where(do_pay, payout_count + 1, payout_count)
            cday = np.where(do_pay, 0, cday)
            peak = np.where(do_pay, np.maximum(peak, cfg.trail_threshold_profit), peak)
            graduated |= payout_count >= cfg.max_payouts

    return dict(profit=profit, peak=peak, alive=alive, graduated=graduated,
                payout_count=payout_count, withdrawn=withdrawn, days_used=days_used)


def summarize(cfg: LFConfig, n: int, rng=None) -> dict:
    r = simulate(cfg, n, rng)
    net = r["withdrawn"] - cfg.challenge_cost
    return dict(
        n=n,
        p_bootstrap_survive=float((r["payout_count"] + r["alive"].astype(int) > 0).mean()),  # grezzo, vedi p_payout_k
        p_at_least_1_payout=float((r["payout_count"] >= 1).mean()),
        p_at_least_2_payout=float((r["payout_count"] >= 2).mean()),
        p_at_least_3_payout=float((r["payout_count"] >= 3).mean()),
        p_at_least_4_payout=float((r["payout_count"] >= 4).mean()),
        p_graduated_5=float(r["graduated"].mean()),
        mean_withdrawn=float(r["withdrawn"].mean()),
        median_withdrawn=float(np.median(r["withdrawn"])),
        p_net_positive=float((net > 0).mean()),
        ev_per_challenge=float(net.mean()),
        mean_days_used=float(r["days_used"].mean()),
    )
