| Run | Change | lr | gamma | episodes_per_batch | baseline | normalize_returns | entropy_coef | hidden | Eval return | Compliance | Fines (RWF) | Hard-profile return | Episodes to converge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run01 | baseline (mean baseline, normalised returns) | 0.001 | 0.99 | 8 | mean | True | 0.0 | (64, 64) | +16.7 ± 29.4 | 71% | 528,999 | -11.1 | 2 |
| run02 | no baseline, raw returns | 0.001 | 0.99 | 8 | none | False | 0.0 | (64, 64) | +8.2 ± 22.9 | 61% | 666,870 | -14.6 | 2 |
| run03 | lower learning rate | 0.0003 | 0.99 | 8 | mean | True | 0.0 | (64, 64) | +14.3 ± 19.8 | 69% | 578,106 | -20.9 | 0 |
| run04 | higher learning rate | 0.003 | 0.99 | 8 | mean | True | 0.0 | (64, 64) | +11.7 ± 22.9 | 65% | 575,799 | -4.7 | 2 |
| run05 | gamma=0.95 | 0.001 | 0.95 | 8 | mean | True | 0.0 | (64, 64) | +18.7 ± 22.3 | 74% | 528,264 | -19.3 | 3 |
| run06 | 1 episode per update (high variance) | 0.001 | 0.99 | 1 | mean | True | 0.0 | (64, 64) | +18.2 ± 21.3 | 73% | 534,626 | -21.1 | 3 |
| run07 | 32 episodes per update | 0.001 | 0.99 | 32 | mean | True | 0.0 | (64, 64) | -6.0 ± 20.6 | 55% | 781,795 | -35.3 | 2 |
| run08 | entropy bonus 0.01 | 0.001 | 0.99 | 8 | mean | True | 0.01 | (64, 64) | +16.7 ± 29.4 | 71% | 528,999 | -11.1 | 2 |
| run09 | entropy bonus 0.05 | 0.001 | 0.99 | 8 | mean | True | 0.05 | (64, 64) | +17.4 ± 25.5 | 72% | 527,476 | -16.5 | 2 |
| run10 | bigger net 128x128 relu | 0.001 | 0.99 | 8 | mean | True | 0.0 | (128, 128) | +16.7 ± 29.4 | 71% | 528,999 | -11.1 | 1 |
