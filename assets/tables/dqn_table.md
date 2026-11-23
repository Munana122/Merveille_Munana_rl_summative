| Run | Change | lr | gamma | batch_size | buffer_size | eps_end | eps_decay_frac | target_update | target_interval | double_dqn | loss | Eval return | Compliance | Fines (RWF) | Hard-profile return | Episodes to converge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run01 | baseline | 0.001 | 0.99 | 64 | 50000 | 0.05 | 0.4 | hard | 500 | False | l2 | +18.7 ± 22.0 | 74% | 517,608 | -10.3 | 900 |
| run02 | lower learning rate | 0.0001 | 0.99 | 64 | 50000 | 0.05 | 0.4 | hard | 500 | False | l2 | +14.6 ± 22.1 | 68% | 554,778 | -15.0 | 1 |
| run03 | higher learning rate | 0.005 | 0.99 | 64 | 50000 | 0.05 | 0.4 | hard | 500 | False | l2 | +15.5 ± 20.2 | 67% | 522,772 | -11.5 | 1 |
| run04 | short horizon gamma=0.90 | 0.001 | 0.9 | 64 | 50000 | 0.05 | 0.4 | hard | 500 | False | l2 | +17.5 ± 19.3 | 73% | 481,889 | -9.7 | 1 |
| run05 | small replay buffer (5k) | 0.001 | 0.99 | 64 | 5000 | 0.05 | 0.4 | hard | 500 | False | l2 | +21.2 ± 21.0 | 72% | 452,784 | -5.4 | 1 |
| run06 | large batch 256 | 0.001 | 0.99 | 256 | 50000 | 0.05 | 0.4 | hard | 500 | False | l2 | +23.5 ± 21.5 | 77% | 394,984 | -0.9 | 808 |
| run07 | fast epsilon decay (10%) | 0.001 | 0.99 | 64 | 50000 | 0.05 | 0.1 | hard | 500 | False | l2 | +29.8 ± 24.1 | 82% | 334,876 | -5.2 | 1 |
| run08 | slow epsilon decay (80%), higher floor | 0.001 | 0.99 | 64 | 50000 | 0.1 | 0.8 | hard | 500 | False | l2 | +12.0 ± 19.4 | 66% | 564,745 | -16.0 | 1 |
| run09 | soft target updates tau=0.005 | 0.001 | 0.99 | 64 | 50000 | 0.05 | 0.4 | soft | 500 | False | l2 | +19.6 ± 24.8 | 76% | 455,922 | -5.4 | 693 |
| run10 | double DQN + smooth L1 + infrequent hard target | 0.001 | 0.99 | 64 | 50000 | 0.05 | 0.4 | hard | 2000 | True | smooth_l1 | +19.8 ± 20.8 | 73% | 555,448 | -12.1 | 1 |
