# Headline results

Random Forest, held-out test set, mean over seeds. All numbers are percentages.

## Detection rate (recall): share of attacks caught - Random flip (messy attacker)

| Defence | 0% poisoned | 5% poisoned | 10% poisoned | 20% poisoned | 30% poisoned | 40% poisoned |
|---|---|---|---|---|---|---|
| No defence | 99.6 ± 0.0 | 98.9 ± 0.2 | 97.7 ± 0.2 | 92.9 ± 0.5 | 84.1 ± 0.5 | 69.1 ± 0.9 |
| Ask the neighbours (kNN relabel) | 99.3 ± 0.1 | 99.2 ± 0.1 | 99.3 ± 0.1 | 98.8 ± 0.1 | 95.0 ± 0.6 | 81.0 ± 1.3 |
| Second opinion (cross-val filter) | 99.3 ± 0.1 | 99.2 ± 0.1 | 99.2 ± 0.1 | 99.0 ± 0.1 | 98.7 ± 0.3 | 95.9 ± 0.5 |
| Remove the weird ones (outlier filter) | 96.1 ± 0.4 | 97.1 ± 0.4 | 96.5 ± 0.9 | 94.1 ± 0.7 | 87.8 ± 1.3 | 73.8 ± 2.3 |

## Detection rate (recall): share of attacks caught - Targeted flip (sneaky attacker)

| Defence | 0% poisoned | 5% poisoned | 10% poisoned | 20% poisoned | 30% poisoned | 40% poisoned |
|---|---|---|---|---|---|---|
| No defence | 99.6 ± 0.0 | 97.0 ± 0.2 | 91.8 ± 0.3 | 63.2 ± 0.6 | 21.3 ± 0.2 | 3.1 ± 0.1 |
| Ask the neighbours (kNN relabel) | 99.3 ± 0.1 | 99.2 ± 0.1 | 98.6 ± 0.1 | 72.4 ± 0.6 | 9.2 ± 0.6 | 0.0 ± 0.1 |
| Second opinion (cross-val filter) | 99.3 ± 0.1 | 99.0 ± 0.1 | 98.4 ± 0.3 | 87.2 ± 0.8 | 0.4 ± 0.2 | 0.0 ± 0.0 |
| Remove the weird ones (outlier filter) | 96.1 ± 0.4 | 94.4 ± 0.7 | 91.2 ± 0.8 | 68.5 ± 1.4 | 31.5 ± 2.0 | 12.7 ± 2.2 |

## False-alarm rate (FPR): share of normal traffic wrongly flagged - Random flip (messy attacker)

| Defence | 0% poisoned | 5% poisoned | 10% poisoned | 20% poisoned | 30% poisoned | 40% poisoned |
|---|---|---|---|---|---|---|
| No defence | 0.1 ± 0.1 | 0.4 ± 0.1 | 0.8 ± 0.1 | 3.1 ± 0.2 | 9.5 ± 0.6 | 25.1 ± 0.6 |
| Ask the neighbours (kNN relabel) | 0.4 ± 0.1 | 0.3 ± 0.0 | 0.4 ± 0.1 | 0.5 ± 0.2 | 2.5 ± 0.4 | 12.8 ± 0.7 |
| Second opinion (cross-val filter) | 0.2 ± 0.1 | 0.2 ± 0.1 | 0.2 ± 0.1 | 0.2 ± 0.1 | 0.4 ± 0.2 | 2.2 ± 0.8 |
| Remove the weird ones (outlier filter) | 2.2 ± 1.6 | 0.8 ± 0.3 | 1.1 ± 0.2 | 3.5 ± 1.2 | 9.3 ± 0.7 | 24.6 ± 1.5 |

## False-alarm rate (FPR): share of normal traffic wrongly flagged - Targeted flip (sneaky attacker)

| Defence | 0% poisoned | 5% poisoned | 10% poisoned | 20% poisoned | 30% poisoned | 40% poisoned |
|---|---|---|---|---|---|---|
| No defence | 0.1 ± 0.1 | 0.1 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Ask the neighbours (kNN relabel) | 0.4 ± 0.1 | 0.3 ± 0.1 | 0.2 ± 0.1 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Second opinion (cross-val filter) | 0.2 ± 0.1 | 0.1 ± 0.0 | 0.1 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Remove the weird ones (outlier filter) | 2.2 ± 1.6 | 0.3 ± 0.1 | 0.2 ± 0.0 | 0.1 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

## F1 score - Random flip (messy attacker)

| Defence | 0% poisoned | 5% poisoned | 10% poisoned | 20% poisoned | 30% poisoned | 40% poisoned |
|---|---|---|---|---|---|---|
| No defence | 99.7 ± 0.0 | 99.2 ± 0.1 | 98.4 ± 0.1 | 94.6 ± 0.3 | 86.3 ± 0.3 | 69.8 ± 0.5 |
| Ask the neighbours (kNN relabel) | 99.4 ± 0.0 | 99.4 ± 0.1 | 99.4 ± 0.1 | 99.1 ± 0.1 | 96.0 ± 0.5 | 82.8 ± 1.1 |
| Second opinion (cross-val filter) | 99.5 ± 0.0 | 99.5 ± 0.1 | 99.5 ± 0.1 | 99.4 ± 0.1 | 99.1 ± 0.2 | 96.6 ± 0.3 |
| Remove the weird ones (outlier filter) | 96.8 ± 1.1 | 98.0 ± 0.3 | 97.6 ± 0.4 | 95.0 ± 0.6 | 88.5 ± 0.5 | 73.0 ± 1.1 |

## F1 score - Targeted flip (sneaky attacker)

| Defence | 0% poisoned | 5% poisoned | 10% poisoned | 20% poisoned | 30% poisoned | 40% poisoned |
|---|---|---|---|---|---|---|
| No defence | 99.7 ± 0.0 | 98.4 ± 0.1 | 95.7 ± 0.2 | 77.4 ± 0.4 | 35.1 ± 0.3 | 6.1 ± 0.2 |
| Ask the neighbours (kNN relabel) | 99.4 ± 0.0 | 99.4 ± 0.1 | 99.1 ± 0.0 | 84.0 ± 0.4 | 16.8 ± 1.0 | 0.1 ± 0.1 |
| Second opinion (cross-val filter) | 99.5 ± 0.0 | 99.4 ± 0.1 | 99.1 ± 0.1 | 93.2 ± 0.5 | 0.8 ± 0.4 | 0.0 ± 0.0 |
| Remove the weird ones (outlier filter) | 96.8 ± 1.1 | 96.9 ± 0.4 | 95.3 ± 0.4 | 81.2 ± 1.0 | 47.9 ± 2.4 | 22.5 ± 3.4 |

## Share of poisoned rows the defence fixed or removed - Random flip (messy attacker)

| Defence | 0% poisoned | 5% poisoned | 10% poisoned | 20% poisoned | 30% poisoned | 40% poisoned |
|---|---|---|---|---|---|---|
| Ask the neighbours (kNN relabel) | - | 99.2 ± 0.4 | 99.2 ± 0.1 | 96.0 ± 0.4 | 83.8 ± 0.7 | 62.7 ± 0.8 |
| Second opinion (cross-val filter) | - | 99.3 ± 0.3 | 99.5 ± 0.1 | 99.3 ± 0.2 | 98.7 ± 0.4 | 94.1 ± 0.2 |
| Remove the weird ones (outlier filter) | - | 56.4 ± 6.3 | 36.1 ± 8.8 | 20.1 ± 2.7 | 15.6 ± 0.7 | 12.1 ± 1.1 |

## Share of poisoned rows the defence fixed or removed - Targeted flip (sneaky attacker)

| Defence | 0% poisoned | 5% poisoned | 10% poisoned | 20% poisoned | 30% poisoned | 40% poisoned |
|---|---|---|---|---|---|---|
| Ask the neighbours (kNN relabel) | - | 98.8 ± 0.2 | 95.2 ± 0.8 | 54.6 ± 0.9 | 9.8 ± 0.6 | 0.1 ± 0.1 |
| Second opinion (cross-val filter) | - | 98.5 ± 0.4 | 98.2 ± 0.4 | 81.9 ± 1.1 | 1.3 ± 0.3 | 0.0 ± 0.0 |
| Remove the weird ones (outlier filter) | - | 57.4 ± 11.4 | 33.2 ± 3.5 | 22.1 ± 1.4 | 17.7 ± 1.1 | 14.7 ± 1.7 |
