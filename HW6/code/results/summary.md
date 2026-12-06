# HW6 MLP results

Test accuracy is measured after the final epoch (as main.py does). "Best" is the highest test accuracy seen at any epoch.

## Default parameters

| Run | Batch | LR | Final test acc | Best test acc (epoch) | Final train acc | Final train loss | Time (s) |
|---|---|---|---|---|---|---|---|
| default | 16 | 0.01 | **48.22%** | 50.28% (7) | 71.47% | 0.875 | 42.9 |

Per-epoch: e0: loss 1.681 / train 40.3% / test 44.3%, e1: loss 1.507 / train 46.7% / test 46.2%, e2: loss 1.425 / train 49.5% / test 47.1%, e3: loss 1.356 / train 52.0% / test 49.5%, e4: loss 1.299 / train 54.1% / test 47.6%, e5: loss 1.252 / train 55.8% / test 49.1%, e6: loss 1.194 / train 58.2% / test 48.5%, e7: loss 1.167 / train 59.3% / test 50.3%, e8: loss 1.120 / train 61.1% / test 47.9%, e9: loss 1.093 / train 62.2% / test 48.5%, e10: loss 1.045 / train 63.9% / test 49.0%, e11: loss 1.041 / train 64.1% / test 48.8%, e12: loss 0.986 / train 66.3% / test 49.0%, e13: loss 0.968 / train 67.1% / test 48.4%, e14: loss 0.941 / train 68.3% / test 49.0%, e15: loss 0.926 / train 69.3% / test 48.7%, e16: loss 0.914 / train 69.7% / test 48.7%, e17: loss 0.887 / train 70.7% / test 48.6%, e18: loss 0.873 / train 71.2% / test 47.7%, e19: loss 0.875 / train 71.5% / test 48.2%

## Batch-size sweep

| Run | Batch | LR | Final test acc | Best test acc (epoch) | Final train acc | Final train loss | Time (s) |
|---|---|---|---|---|---|---|---|
| batch=8 | 8 | 0.01 | **33.02%** | 39.11% (3) | 42.12% | 1.706 | 83.8 |
| batch=16 | 16 | 0.01 | **48.22%** | 50.28% (7) | 71.47% | 0.875 | 41.9 |
| batch=32 | 32 | 0.01 | **52.28%** | 54.25% (7) | 85.75% | 0.416 | 20.7 |
| batch=64 | 64 | 0.01 | **53.63%** | 55.04% (9) | 90.83% | 0.263 | 10.2 |

![Batch-size sweep](batch_sweep.png)

## Learning-rate sweep (best batch size)

| Run | Batch | LR | Final test acc | Best test acc (epoch) | Final train acc | Final train loss | Time (s) |
|---|---|---|---|---|---|---|---|
| lr=0.01 | 64 | 0.01 | **53.63%** | 55.04% (9) | 90.83% | 0.263 | 10.3 |
| lr=0.001 | 64 | 0.001 | **55.00%** | 55.00% (19) | 67.30% | 0.946 | 10.0 |
| lr=0.0001 | 64 | 0.0001 | **41.75%** | 41.75% (19) | 41.37% | 1.670 | 10.0 |
| lr=1e-05 | 64 | 1e-05 | **26.12%** | 26.12% (19) | 25.49% | 2.177 | 10.1 |

![Learning-rate sweep (best batch size)](lr_sweep.png)

## Learning-rate sweep (batch 16)

| Run | Batch | LR | Final test acc | Best test acc (epoch) | Final train acc | Final train loss | Time (s) |
|---|---|---|---|---|---|---|---|
| lr=0.01 | 16 | 0.01 | **48.22%** | 50.28% (7) | 71.47% | 0.875 | 43.7 |
| lr=0.001 | 16 | 0.001 | **53.48%** | 55.18% (14) | 84.83% | 0.437 | 42.5 |
| lr=0.0001 | 16 | 0.0001 | **51.85%** | 51.85% (19) | 54.65% | 1.301 | 42.1 |
| lr=1e-05 | 16 | 1e-05 | **34.05%** | 34.05% (19) | 33.61% | 1.885 | 41.9 |

![Learning-rate sweep (batch 16)](lr_batch16_sweep.png)
