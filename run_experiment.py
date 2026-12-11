"""
run_experiment.py - compare 4 detectors on simulated BB84 timelines.

  static 11 %   : alert if QBER > 11 %   (asymptotic BB84 abort limit, Shor & Preskill 2000)
  static 7 %    : a 'tight' threshold an operator might choose to be safer
  fuzzy         : Mamdani FIS (detectors.py), alert if risk >= 60
  bayes         : alert if P(attack | data) >= 0.5

Parameters of the fuzzy system and the Bayes priors were fixed BEFORE the evaluation
seeds were drawn (seed 0 was used only to look at the curves). Evaluation: seeds 1..20.
Ground truth = Eve schedule of the simulation (never given to a detector).
"""
import csv, sys
import numpy as np
from qkd_sim import simulate_window, make_timeline
from detectors import FuzzyMonitor, bayes_posterior, ALERT_AT

SEEDS = range(1, 21)
fz = FuzzyMonitor()


def run_timeline(seed):
    rng = np.random.default_rng(seed)
    loss, e_opt, f, kind = make_timeline(rng)
    rows, hist = [], []                      # hist: QBER of windows NOT alerted (baseline)
    for t in range(len(f)):
        w = simulate_window(rng, loss[t], e_opt[t], f[t])
        base = np.median(hist[-15:]) if len(hist) >= 5 else 2.0
        jump = w["qber"] - base
        risk = fz.infer(w["qber"], jump, w["loss_db"])
        post = bayes_posterior(w["n_err"], w["n_sift"], w["loss_db"])
        alert = {"static11": w["qber"] > 11, "static7": w["qber"] > 7,
                 "fuzzy": risk >= ALERT_AT, "bayes": post >= 0.5}
        if not alert["fuzzy"]:               # quarantine: alerted windows never update baseline
            hist.append(w["qber"])
        rows.append(dict(t=t, seed=seed, kind=kind[t], f=f[t], qber=w["qber"], loss=w["loss_db"],
                         jump=jump, risk=risk, post=post, **{f"alert_{k}": v for k, v in alert.items()}))
    return rows


def main():
    all_rows = [r for s in SEEDS for r in run_timeline(s)]
    with open("results/windows.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(all_rows[0])); wr.writeheader(); wr.writerows(all_rows)

    dets = ["static11", "static7", "fuzzy", "bayes"]
    fog = lambda r: 50 <= r["t"] % 600 < 62 or 150 <= r["t"] < 162 or 250 <= r["t"] < 262 or 350 <= r["t"] < 362 or 520 <= r["t"] < 532
    groups = {
        "clean (all)":       lambda r: r["kind"] == "clean",
        "clean + fog only":  lambda r: r["kind"] == "clean" and fog(r),
        "partial f=0.12/0.20": lambda r: r["kind"] == "partial",
        "full intercept":    lambda r: r["kind"] == "full",
        "slow ramp (0->0.4)": lambda r: r["kind"] == "ramp",
    }
    out = ["| group | windows | " + " | ".join(dets) + " |", "|---|---|" + "---|" * len(dets)]
    summary = {}
    for g, sel in groups.items():
        rs = [r for r in all_rows if sel(r)]
        vals = [100 * np.mean([r[f"alert_{d}"] for r in rs]) for d in dets]
        summary[g] = vals
        out.append(f"| {g} | {len(rs)} | " + " | ".join(f"{v:.1f} %" for v in vals) + " |")
    # ramp: first window (after ramp start) at which each detector alerts, median over seeds
    delays = {}
    for d in dets:
        ds = []
        for s in SEEDS:
            rs = [r for r in all_rows if r["seed"] == s and r["kind"] == "ramp"]
            hit = next((i for i, r in enumerate(rs) if r[f"alert_{d}"]), None)
            ds.append(np.nan if hit is None else rs[hit]["f"])
        delays[d] = ds
    out += ["", "Ramp attack: attacked fraction f at the first alert (median over 20 seeds; lower = earlier)", ""]
    out += ["| detector | median f at first alert | seeds with NO alert in ramp |", "|---|---|---|"]
    for d in dets:
        a = np.array(delays[d]); out.append(f"| {d} | {np.nanmedian(a):.2f} | {int(np.isnan(a).sum())}/20 |")
    text = "\n".join(out)
    open("results/metrics.md", "w", encoding="utf-8").write(text + "\n")
    print(text)
    plot(all_rows)


def plot(rows):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = [x for x in rows if x["seed"] == 1]
    t = [x["t"] for x in r]
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True, facecolor="#0E1726")
    for a in ax:
        a.set_facecolor("#0E1726"); a.tick_params(colors="#AAB7CC")
        for s in a.spines.values(): s.set_color("#3A4A66")
    ax[0].plot(t, [x["qber"] for x in r], color="#6FE3C1", lw=1.2)
    ax[0].axhline(11, color="#FFB86B", ls="--", lw=1); ax[0].text(2, 11.6, "static 11 %", color="#FFB86B", fontsize=9)
    ax[0].set_ylabel("QBER, %", color="#E8EEF8"); ax[0].set_ylim(0, 30)
    ax[1].plot(t, [x["loss"] for x in r], color="#8AA4FF", lw=1.2)
    ax[1].set_ylabel("loss, dB", color="#E8EEF8")
    ax[2].plot(t, [x["risk"] for x in r], color="#FF7A90", lw=1.4, label="fuzzy risk")
    ax[2].axhline(60, color="#FFB86B", ls="--", lw=1); ax[2].set_ylim(0, 100)
    ax[2].set_ylabel("fuzzy risk 0-100", color="#E8EEF8"); ax[2].set_xlabel("monitoring window", color="#E8EEF8")
    for a in ax:
        for lo, hi, c in ((100, 125, "#FF7A90"), (200, 225, "#FF7A90"), (300, 315, "#FF7A90"), (400, 500, "#FF7A90")):
            a.axvspan(lo, hi, color=c, alpha=0.16, lw=0)
        for s in (50, 150, 250, 350, 520):
            a.axvspan(s, s + 12, color="#8AA4FF", alpha=0.16, lw=0)
    ax[0].set_title("seed 1: red = real attack (ground truth), blue = fog (no attacker)", color="#E8EEF8", fontsize=10)
    fig.tight_layout(); fig.savefig("results/timeline.png", dpi=150, facecolor=fig.get_facecolor())

    from detectors import MF
    xs = {"qber": np.linspace(0, 25, 500), "jump": np.linspace(-4, 12, 500), "loss": np.linspace(0, 25, 500)}
    titles = {"qber": "QBER, %", "jump": "QBER jump vs baseline, pp", "loss": "channel loss, dB"}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2), facecolor="#0E1726")
    for a, v in zip(ax, MF):
        a.set_facecolor("#0E1726")
        for name, f in MF[v].items(): a.plot(xs[v], f(xs[v]), lw=2, label=name)
        a.set_title(titles[v], color="#E8EEF8", fontsize=10); a.tick_params(colors="#AAB7CC")
        a.legend(facecolor="#16233A", labelcolor="#E8EEF8", fontsize=8, edgecolor="#3A4A66")
        for s in a.spines.values(): s.set_color("#3A4A66")
    fig.tight_layout(); fig.savefig("results/membership_functions.png", dpi=150, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
