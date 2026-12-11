# Fuzzy logic and probabilistic reasoning for QKD monitoring

Student project, Topic 12 - *Fuzzy Logic and Probabilistic Reasoning in QKD*.
Companion to Topic 8 (*Quantum Data and Adversarial ML*): there we saw that a fixed QBER
threshold can be bypassed and that simulators can mislead. Here we **build** a small
simulator, **model one attack that slips under the threshold**, and compare three ways of
turning noisy QKD telemetry into an *alert*.

> **Scope.** The monitor only raises or does not raise an *alert* for investigation.
> It never approves a quantum key. Key acceptance stays with the QKD protocol
> (error estimation + privacy amplification). A fuzzy score is **not** a security proof.

## 1. Repository guide

| File | What it does |
|---|---|
| `qkd_sim.py` | Vectorised BB84 simulator: loss, dark counts, misalignment, partial intercept-resend Eve, timeline generator (fog episodes + attack schedule). |
| `detectors.py` | The three detectors: static threshold, **Mamdani fuzzy system** (membership functions + 9 rules + centroid), **Bayesian posterior** `P(attack | data)`. |
| `trace_example.py` | Hand-checkable numerical trace: inputs -> memberships -> fired rules -> defuzzified risk -> decision. |
| `run_experiment.py` | 20 independent simulated timelines x 600 windows; writes `results/metrics.md`, `results/windows.csv`, figures. |
| `results/` | Generated output (`timeline.png`, `membership_functions.png`, `metrics.md`, `windows.csv`). |

```powershell
pip install -r requirements.txt
python trace_example.py       # the worked example from the slides (seconds)
python run_experiment.py      # full experiment (about 3 minutes)
```

## 2. The model

**Simulator (per window of 200 000 pulses).** Alice sends random bits in random bases; Eve
intercepts a fraction `f` of the pulses in a random basis and resends; the channel has loss
`L` dB, detector efficiency 0.25, dark-count probability 1e-4 per gate and a misalignment
error `e_opt` (about 1.5 %). Bob sifts matching bases. Detectors see only **QBER**,
**loss estimated from the click rate**, and the **jump** of QBER over a baseline.

Textbook check: with `f = 1` the QBER rises by 25 percentage points; a partial attack adds
`0.25 f`. So `f = 0.2` adds about 5 pp and still stays below the 11 % limit.

**Ground truth** is the Eve schedule written by the simulator (Eve ON / OFF). It is never a
detector input (Topic 8: *a model prediction is not ground truth*).

**Environment.** Slow sinusoidal loss drift + five *fog* episodes (loss +6..8 dB and
misalignment +2..3 pp, **no attacker**). Attack episodes: partial `f=0.12`, partial `f=0.20`,
full intercept `f=1`, and a **slow ramp** `f: 0 -> 0.4` over 100 windows.

### Fuzzy system (Mamdani)
Inputs and membership functions (trapezoids/triangles, see `detectors.py`):

* **QBER** (%): Low (0,0,2.5,5) - Medium (3.5,5.5,8,10.5) - High (8.5,11,25,25)
* **Jump** = QBER minus baseline (pp): Stable (..,0.8,2) - Rising (1,2.8,4.5) - Sudden (3.5,5.5,25,25)
* **Loss** (dB): Normal (0,0,9,13) - High (9,13,40,40)
* **Risk** (output, 0-100): Low - Medium - High

Rules (AND = min, aggregation = max, defuzzification = centroid):

| # | IF QBER | AND jump | AND loss | THEN risk |
|---|---|---|---|---|
| R1 | Low | Stable | - | Low |
| R2 | Low | Rising | - | Medium |
| R3 | Low | Sudden | - | Medium |
| R4 | Medium | Stable | High | Low (noise explained by loss) |
| R5 | Medium | Stable | Normal | Medium |
| R6 | Medium | Rising | High | Medium |
| R7 | Medium | Rising | Normal | High |
| R8 | Medium | Sudden | - | High |
| R9 | High | - | - | High |

Decision: risk < 35 NORMAL, 35-60 WATCH, >= 60 ALERT. The baseline is the median QBER of
the last 15 windows that were **not** alerted (alerted windows are quarantined).

### Worked example (`trace_example.py`)
Case A - hidden partial attack: QBER 7.0 %, jump 5.0 pp, loss 7 dB.
`mu(QBER=Medium)=1.00`, `mu(jump=Sudden)=0.75`, `mu(loss=Normal)=1.00` -> only **R8** fires with
strength `min(1, 0.75) = 0.75` -> output set *High* clipped at 0.75 -> centroid **81.8** -> ALERT.
The static 11 % rule says "no alert".

Case B - fog, no attacker: QBER 5.0 %, jump 3.0 pp, loss 14 dB. Only **R6** fires (0.75) ->
centroid **50.0** -> WATCH, not ALERT.

### Bayesian detector
`H0`: QBER = benign error `e ~ U(0.2 %, 6 %)` + dark-count term. `H1`: same plus `0.25 f` with
`f ~ U(0.05, 1)`. Binomial likelihood of the observed error count, marginalised over the priors,
prior `P(Eve)=0.10`. It has no memory of the baseline, which is why it is very conservative.

## 3. Results (20 seeds, 600 windows each)

Percentage of windows in each group on which the detector raised an ALERT:

| group | windows | static 11 % | static 7 % | fuzzy | Bayes |
|---|---|---|---|---|---|
| clean (all) | 8800 | 0.0 % | 0.1 % | 1.6 % | 0.0 % |
| clean + fog only | 1200 | 0.0 % | 0.7 % | 11.8 % | 0.0 % |
| partial attack f=0.12 / 0.20 | 1000 | 0.0 % | 1.2 % | **98.8 %** | 10.2 % |
| full intercept f=1 | 300 | 100 % | 100 % | 100 % | 100 % |
| slow ramp f: 0 -> 0.4 | 1900 | 4.5 % | 45.9 % | 32.6 % | 49.4 % |

Median attacked fraction `f` at the first alert during the ramp: static 11 % **0.37**, static 7 % 0.22,
fuzzy **0.16**, Bayes 0.21 (lower = earlier warning).

**Reading the table honestly.**
* The 11 % rule never sees a partial attack - exactly the weakness discussed in Topic 8.
* The fuzzy system catches almost all partial attacks, **but pays with false alarms during fog (11.8 %)**.
* The Bayesian detector is the most conservative: no false alarms, but it misses most small attacks.
* On the slow ramp the fuzzy system warns earliest, yet only 32.6 % of ramp windows are alerted:
  a patient attacker who stays inside the "medium" zone is still a problem.

## 4. Limitations (please read)

1. **Synthetic data.** All numbers come from our own simulator. It has no detector afterpulsing,
   no timing jitter, no basis-dependent efficiency, no finite-key effects and no real device drift.
   Results on hardware may differ a lot. The same warning applies to the 2026 preprints we cite:
   they also evaluate on simulated telemetry.
2. **Hand-set membership functions.** The numbers (2.5, 5.5, 11 ...) are expert-style choices,
   fixed before the 20 evaluation seeds, but they were shaped by the same simulator. They must be
   re-calibrated for every real system.
3. **Only one attack family** (intercept-resend) plus a slow ramp. It is not a worst case. Detector-blinding
   style attacks (Lydersen et al., 2010) can steal the key **without raising QBER at all**, so no
   QBER-based monitor can see them.
4. **Adaptive attacker.** The baseline is learned from "not alerted" windows. An adversary who ramps up slowly
   poisons it (see the ramp row) - a data-poisoning problem of the Topic 8 kind.
5. **Fuzzy membership is not probability.** `mu = 0.75` means "75 % Sudden" (degree of truth of a vague word),
   not "75 % chance of an attacker". That is why we also show the Bayesian view.
6. **Not a security decision.** An alert triggers investigation; it neither proves nor excludes
   an eavesdropper.

## 5. References

1. L. A. Zadeh, "Fuzzy sets", *Information and Control* 8(3), 338-353 (1965).
2. E. H. Mamdani, S. Assilian, "An experiment in linguistic synthesis with a fuzzy logic controller", *Int. J. Man-Machine Studies* 7(1), 1-13 (1975).
3. C. H. Bennett, G. Brassard, "Quantum cryptography: public key distribution and coin tossing", *Proc. IEEE Int. Conf. Computers, Systems and Signal Processing*, 175-179 (1984).
4. P. W. Shor, J. Preskill, "Simple proof of security of the BB84 quantum key distribution protocol", *Phys. Rev. Lett.* 85, 441 (2000).
5. V. Scarani et al., "The security of practical quantum key distribution", *Rev. Mod. Phys.* 81, 1301 (2009).
6. M. Tomamichel, C. C. W. Lim, N. Gisin, R. Renner, "Tight finite-key analysis for quantum cryptography", *Nature Communications* 3, 634 (2012).
7. L. Lydersen et al., "Hacking commercial quantum cryptography systems by tailored bright illumination", *Nature Photonics* 4, 686-689 (2010), doi:10.1038/nphoton.2010.214.
8. Y. Dodis, R. Ostrovsky, L. Reyzin, A. Smith, "Fuzzy extractors", *SIAM J. Computing* 38(1), 97-139 (2008). *(Different "fuzzy": error-tolerant key derivation, not fuzzy logic.)*
9. ETSI White Paper No. 27, "Implementation Security of Quantum Cryptography" (2018).
10. S. Gupta, "Physics-aware temporal feature engineering for eavesdropping detection in BBM92 QKD", IACR ePrint 2026/1282 (preprint, simulated data).
11. E. T. Jaynes, *Probability Theory: The Logic of Science*, Cambridge University Press (2003).
12. NIST AI 100-2e2025, *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations*.
