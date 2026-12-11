"""
qkd_sim.py - a small, vectorised BB84 simulator (prepare-and-measure, weak-pulse
idealised as single photons) with the three things a monitoring layer cares about:

  * channel loss (dB) and detector efficiency
  * detector dark counts  -> extra errors when the signal is weak (high loss)
  * optical misalignment  -> a baseline error rate e_opt
  * Eve: partial intercept-resend attack on a fraction f of the pulses

Every window returns ONLY what Alice/Bob can really observe on the classical side
(click rate, sifted count, error count). The ground truth (f_eve > 0) is kept
separately, because it is known from the experiment design and is NOT a feature.

EDUCATIONAL MODEL - it is not a model of any real device (see README, "Limitations").
"""
import numpy as np

ETA = 0.25          # detector efficiency
DARK = 1e-4         # dark-count probability per gate
N_PULSES = 200_000  # pulses per monitoring window


def simulate_window(rng, loss_db, e_opt, f_eve, n=N_PULSES):
    a_bit = rng.integers(0, 2, n)
    a_basis = rng.integers(0, 2, n)
    b_basis = rng.integers(0, 2, n)

    # --- Eve: intercept-resend on a fraction f_eve of pulses -----------------
    attacked = rng.random(n) < f_eve
    e_basis = rng.integers(0, 2, n)
    e_bit = np.where(e_basis == a_basis, a_bit, rng.integers(0, 2, n))
    sent_bit = np.where(attacked, e_bit, a_bit)
    sent_basis = np.where(attacked, e_basis, a_basis)

    # --- channel + detector ---------------------------------------------------
    p_sig = 10 ** (-loss_db / 10) * ETA
    click_sig = rng.random(n) < p_sig
    click_dark = rng.random(n) < DARK
    click = click_sig | click_dark

    # --- Bob's result ---------------------------------------------------------
    b_bit = np.where(sent_basis == b_basis, sent_bit, rng.integers(0, 2, n))
    b_bit = np.where(click_sig, b_bit ^ (rng.random(n) < e_opt), rng.integers(0, 2, n))

    sifted = click & (a_basis == b_basis)
    errors = sifted & (b_bit != a_bit)
    n_click, n_sift, n_err = int(click.sum()), int(sifted.sum()), int(errors.sum())

    qber = 100.0 * n_err / max(n_sift, 1)
    det_rate = max(n_click / n - DARK, 1e-9)
    loss_est = -10 * np.log10(det_rate / ETA)       # what Bob can infer from clicks
    return {"qber": qber, "loss_db": float(loss_est), "n_sift": n_sift, "n_err": n_err}


def make_timeline(rng, T=600):
    """Environment + attack schedule. Returns per-window (loss_db, e_opt, f_eve, kind)."""
    i = np.arange(T)
    loss = 7 + 2 * np.sin(2 * np.pi * i / 120) + rng.normal(0, 0.3, T)
    e_opt = 0.015 + rng.normal(0, 0.002, T)
    # natural 'fog / turbulence' episodes: more loss AND more misalignment, NO attacker
    for s in (50, 150, 250, 350, 520):
        loss[s:s + 12] += rng.uniform(6, 8)
        e_opt[s:s + 12] += rng.uniform(0.02, 0.03)
    f = np.zeros(T)
    kind = np.array(["clean"] * T, dtype=object)
    f[100:125], kind[100:125] = 0.12, "partial"      # stealthy: adds ~3 pp QBER
    f[200:225], kind[200:225] = 0.20, "partial"      # adds ~5 pp QBER
    f[300:315], kind[300:315] = 1.00, "full"         # textbook ~25 % QBER
    f[400:500] = np.linspace(0.0, 0.40, 100)         # slow ramp ('boiling frog')
    kind[400:500] = "ramp"
    kind[(kind == "ramp") & (f < 0.02)] = "clean"    # first windows are not yet an attack
    return loss, np.clip(e_opt, 0.002, None), f, kind
