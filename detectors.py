"""
detectors.py - three ways to turn one monitoring window into a decision.

 1. StaticThreshold  : alert if QBER > thr            (what deployed systems do)
 2. FuzzyMonitor     : Mamdani fuzzy inference system, 3 inputs, 9 rules, centroid
 3. BayesMonitor     : posterior P(attack | errors, sifted bits, loss)

None of them approves a key. They only raise / do not raise an ALERT for a human or
for the QKD post-processing to investigate (see README).
"""
import numpy as np

# ------------------------------------------------------------------ fuzzy sets
def trap(x, a, b, c, d):
    """Trapezoid membership: 0 below a, ramps to 1 at b, flat to c, ramps to 0 at d.
    (a == b or c == d gives a vertical edge.)"""
    x = np.asarray(x, dtype=float)
    up = np.where(b > a, (x - a) / max(b - a, 1e-12), (x >= b).astype(float))
    dn = np.where(d > c, (d - x) / max(d - c, 1e-12), (x <= c).astype(float))
    return np.clip(np.minimum(up, dn), 0, 1)


def tri(x, a, b, c):
    return trap(x, a, b, b, c)


# ---- membership functions (the "expert knowledge" of the system) -------------
MF = {
    "qber": {  # percent
        "Low":    lambda x: trap(x, 0, 0, 2.5, 5),
        "Medium": lambda x: trap(x, 3.5, 5.5, 8, 10.5),
        "High":   lambda x: trap(x, 8.5, 11, 25, 25),
    },
    "jump": {  # QBER now minus QBER baseline, percentage points
        "Stable":  lambda x: trap(x, -10, -10, 0.8, 2),
        "Rising":  lambda x: tri(x, 1, 2.8, 4.5),
        "Sudden":  lambda x: trap(x, 3.5, 5.5, 25, 25),
    },
    "loss": {  # dB
        "Normal": lambda x: trap(x, 0, 0, 9, 13),
        "High":   lambda x: trap(x, 9, 13, 40, 40),
    },
}
RISK = {  # output variable, 0..100
    "Low":    lambda x: trap(x, 0, 0, 20, 45),
    "Medium": lambda x: tri(x, 30, 50, 70),
    "High":   lambda x: trap(x, 55, 80, 100, 100),
}
# (qber, jump, loss) -> risk ; None = "don't care".   AND = min, aggregation = max
RULES = [
    ("Low",    "Stable", None,     "Low"),
    ("Low",    "Rising", None,     "Medium"),
    ("Low",    "Sudden", None,     "Medium"),
    ("Medium", "Stable", "High",   "Low"),      # noisy but explained by loss
    ("Medium", "Stable", "Normal", "Medium"),
    ("Medium", "Rising", "High",   "Medium"),
    ("Medium", "Rising", "Normal", "High"),
    ("Medium", "Sudden", None,     "High"),
    ("High",   None,     None,     "High"),
]
ALERT_AT, WATCH_AT = 60.0, 35.0
_Y = np.linspace(0, 100, 1001)


class FuzzyMonitor:
    def infer(self, qber, jump, loss, trace=False):
        # inputs are clamped to the universe of discourse of each variable
        qber, jump, loss = min(max(qber, 0.0), 25.0), min(max(jump, -10.0), 25.0), min(max(loss, 0.0), 40.0)
        mu = {"qber": {k: float(f(qber)) for k, f in MF["qber"].items()},
              "jump": {k: float(f(jump)) for k, f in MF["jump"].items()},
              "loss": {k: float(f(loss)) for k, f in MF["loss"].items()}}
        agg = np.zeros_like(_Y)
        fired = []
        for n, (q, j, l, out) in enumerate(RULES, 1):
            w = min(mu["qber"][q],
                    mu["jump"][j] if j else 1.0,
                    mu["loss"][l] if l else 1.0)
            fired.append((n, w, out))
            agg = np.maximum(agg, np.minimum(w, RISK[out](_Y)))   # Mamdani clip + max
        risk = float((agg * _Y).sum() / agg.sum()) if agg.sum() > 0 else 0.0  # centroid
        return (risk, mu, fired, agg) if trace else risk

    @staticmethod
    def decision(risk):
        return "ALERT" if risk >= ALERT_AT else "WATCH" if risk >= WATCH_AT else "NORMAL"


# -------------------------------------------------------------------- Bayesian
_E = np.linspace(0.002, 0.06, 59)      # prior grid: benign error rate (misalignment+noise)
_F = np.linspace(0.05, 1.0, 96)        # prior grid: fraction attacked, if Eve is present


def bayes_posterior(n_err, n_sift, loss_db, prior_attack=0.10, dark=1e-4, eta=0.25):
    """P(Eve present | n_err errors in n_sift sifted bits).
    H0: q = e + dark-count term,   e ~ U(0.2 %, 6 %)            (unknown benign noise)
    H1: q = e + dark term + 0.25 f, f ~ U(0.05, 1)              (intercept-resend share f)
    Binomial likelihood, marginalised over the uniform priors on a grid (log-space)."""
    p_sig = 10 ** (-loss_db / 10) * eta
    q_dark = 0.5 * dark / (p_sig + dark)
    def loglik(q):
        q = np.clip(q, 1e-9, 1 - 1e-9)
        return n_err * np.log(q) + (n_sift - n_err) * np.log1p(-q)
    l0 = loglik(_E + q_dark)
    l1 = loglik(_E[:, None] + q_dark + 0.25 * _F[None, :]).ravel()
    m = max(l0.max(), l1.max())
    m0 = np.exp(l0 - m).mean()
    m1 = np.exp(l1 - m).mean()
    return prior_attack * m1 / (prior_attack * m1 + (1 - prior_attack) * m0)
