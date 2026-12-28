# PoisonGuard

**Can an attacker switch off a machine-learning intrusion detector just by lying in its training labels, and which cheap defences stop it?**

PoisonGuard is a small, reproducible testbed for data poisoning. It poisons the training labels of an intrusion detector trained on the public NSL-KDD dataset, cleans them with three defences, retrains, and scores the result on test data that is never poisoned.

**In plain English:** an intrusion detector learns from examples labelled "normal" or "attack". An attacker who can change some of those labels teaches it that attacks are normal. This project measures how much damage that does, and which simple checks catch the lies.

![The PoisonGuard pipeline](docs/figures/pipeline.png)

## One-command setup

Needs Python 3.10 or newer. Works on macOS, Linux and Windows.

```bash
python3 run_all.py            # setup -> download + verify data -> 40 tests -> full experiment -> charts (~5 min)
python3 run_all.py --quick    # small version to check everything works (~1 min)
```

`run_all.py` creates a private environment in `.venv/`, installs `requirements.txt`, downloads NSL-KDD (checking its SHA-256 fingerprint), runs the tests, runs the experiment and draws the charts. With `make` installed, `make all`, `make quick`, `make test` and `make demo` do the same.

## Live demo

```bash
.venv/bin/python -m poisonguard.demo                      # the 3-step story (~2 s)
.venv/bin/python -m poisonguard.demo --compare            # every defence side by side
.venv/bin/python -m poisonguard.demo --rate 0.3 --compare # the breaking point
```

## Headline results

Random Forest, held-out test set, mean of 5 seeds. Full tables: [`results/summary.md`](results/summary.md).

| Targeted attack (attack rows relabelled "normal") | 0% | 10% | 20% | 30% |
|---|---|---|---|---|
| Attacks caught, no defence | 99.6% | 91.8% | 63.2% | 21.3% |
| False alarms, no defence | 0.1% | 0.0% | 0.0% | 0.0% |
| Attacks caught, *second opinion* (CV filter) | 99.3% | 98.4% | 87.2% | 0.4% |
| Attacks caught, *ask the neighbours* (kNN relabel) | 99.3% | 98.6% | 72.4% | 9.2% |
| Attacks caught, *remove the weird ones* (outlier filter) | 96.1% | 91.2% | 68.5% | 31.5% |

1. **Targeted poisoning is devastating and silent.** Relabelling 20% of rows cuts detection from 99.6% to 63.2%, while false alarms fall to zero.
2. **The cross-validation filter is the best defence.** It costs almost nothing on clean data (−0.3 points recall, 0.6 s) and restores detection while poisoned labels are a minority of the attacked class.
3. **Every agreement-based defence has a breaking point.** Once lies outnumber honest labels in the attack class (about 30% of all rows here), the defences amplify the poison.
4. **Generic outlier removal is not enough** against label flipping.

![Detection rate as poisoning increases](results/charts/1_detection_rate.png)

## Project structure

```
poisonguard/
├── run_all.py               one command: setup, data, tests, experiment, charts
├── requirements.txt
├── Makefile                 shortcuts (make all / quick / test / demo)
├── poisonguard/             the package
│   ├── config.py            every setting in one place
│   ├── data.py              download + SHA-256 check, load, label, split, preprocess
│   ├── attacks.py           random_flip, targeted_flip
│   ├── defenses.py          none, knn_relabel, cv_filter, outlier_filter
│   ├── detector.py          Random Forest, Logistic Regression
│   ├── metrics.py           recall, precision, F1, FPR, per-family recall, cleaning scores
│   ├── experiment.py        the full grid -> results/
│   ├── charts.py            figures -> results/charts/
│   └── demo.py              the live demo
├── tests/                   40 pytest tests on synthetic data
├── scripts/
│   ├── robustness_checks.py full-size data and kNN-settings checks
│   └── draw_pipeline.py     the pipeline figure
├── results/                 results.csv, summary.csv, summary.md, run_info.json, charts/
└── docs/figures/            the pipeline figure
```

## Method in brief

| | |
|---|---|
| **Data** | NSL-KDD: KDDTrain+ (125,973 rows) and KDDTest+ (22,544 rows), 41 features, labels mapped to normal / attack |
| **Splits** | per seed: 80/20 stratified split of KDDTrain+ → 20,000-row training sample + 25,195-row held-out test; KDDTest+ as a second test set; preprocessing fitted on training rows only |
| **Attacks** | random flip; targeted flip (attack → normal); budget 0, 5, 10, 20, 30, 40% of training rows |
| **Defences** | none; kNN relabel (k = 10, 60% agreement) [Paudice et al. 2018]; cross-validation filter (5 folds) [Brodley & Friedl 1999]; per-class Isolation Forest (10%) |
| **Detectors** | Random Forest (100 trees), Logistic Regression |
| **Repeats** | 5 seeds; mean ± standard deviation |
| **Metrics** | recall, precision, F1, FPR, accuracy, per-family recall, poison found, honest rows touched, run time, latency |

## Tests

```bash
.venv/bin/python -m pytest      # 40 tests, ~3 s, synthetic data only
```

The tests cover every attack, defence and metric (checked against hand calculations), edge cases (one-class training data, tiny inputs, unknown categories, wrong files), a ≥ 0.80 precision/recall target on clean synthetic data, and one *known-limitation* test that documents the breaking point.

## Data, ethics and licensing

- NSL-KDD is a public research dataset from the Canadian Institute for Cybersecurity, University of New Brunswick (https://www.unb.ca/cic/datasets/nsl.html). It contains simulated traffic and no personal data. It is downloaded at run time and **not** stored in this repository.
- All attacks target only models trained locally by this project. No real system, network or third-party model is attacked.
- Automated tests use synthetic data only.

Tavallaee, M., Bagheri, E., Lu, W. and Ghorbani, A. A. (2009) *A detailed analysis of the KDD CUP 99 data set*. IEEE CISDA.

## Author and AI use

Nazim Ahmed Taha Hanachi. Individual university project, November 2026. Built with help from generative AI.
