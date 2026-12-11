"""Hand-checkable numerical trace: inputs -> memberships -> rules -> defuzzification."""
from detectors import FuzzyMonitor, RULES, bayes_posterior

CASES = {
    "A  hidden partial attack (clear weather)": dict(qber=7.0, jump=5.0, loss=7.0, n_sift=2500, n_err=175),
    "B  fog, no attacker (loss is high)":       dict(qber=5.0, jump=3.0, loss=14.0, n_sift=600, n_err=30),
}
fz = FuzzyMonitor()
for name, c in CASES.items():
    risk, mu, fired, agg = fz.infer(c["qber"], c["jump"], c["loss"], trace=True)
    print(f"\n=== Case {name}")
    print(f"inputs: QBER={c['qber']}%  jump={c['jump']} pp  loss={c['loss']} dB")
    for var, d in mu.items():
        print(f"  mu[{var}] = " + ", ".join(f"{k}={v:.2f}" for k, v in d.items()))
    for n, w, out in fired:
        if w > 0:
            r = RULES[n - 1]
            print(f"  rule R{n}: IF qber={r[0]} AND jump={r[1]} AND loss={r[2]} THEN risk={out}   strength={w:.2f}")
    print(f"  centroid risk = {risk:.1f}  ->  {fz.decision(risk)}")
    print(f"  static 11% threshold: {'ALERT' if c['qber'] > 11 else 'no alert'}")
    p = bayes_posterior(c["n_err"], c["n_sift"], c["loss"])
    print(f"  Bayes P(attack | data) = {p:.3f}")
