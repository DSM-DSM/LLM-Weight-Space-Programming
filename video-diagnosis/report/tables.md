# 实验数据表（由脚本自动生成，数值为原始记录）

### ablate_A1_no_diag

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015720 | 18.0377 | 0.4394 | 否 |
| 2 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015500 | 18.0995 | 0.4481 | 否 |
| 3 | gn_gain_rescale+gn_gain_rescale | 40 | 0.016670 | 17.7853 | 0.4254 | 是 |
| 4 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015290 | 18.1602 | 0.4624 | 否 |
| 5 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015150 | 18.1990 | 0.4686 | 否 |

### ablate_A1_no_diag_seed1

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | gn_gain_rescale | 40 | 0.015940 | 17.9775 | 0.4319 | 否 |
| 2 | gn_gain_rescale | 60 | 0.015810 | 18.0142 | 0.4354 | 否 |
| 3 | gn_gain_rescale | 60 | 0.015450 | 18.1142 | 0.4453 | 否 |
| 4 | gn_gain_rescale | 60 | 0.015410 | 18.1259 | 0.4457 | 否 |
| 5 | gn_gain_rescale | 60 | 0.015320 | 18.1521 | 0.4491 | 否 |

### ablate_A1_no_diag_seed2

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | gn_gain_rescale+selective_unfreeze | 40 | 0.013910 | 18.5717 | 0.4817 | 否 |
| 2 | gn_gain_rescale+selective_unfreeze | 40 | 0.013820 | 18.5990 | 0.4856 | 否 |
| 3 | gn_gain_rescale+selective_unfreeze | 40 | 0.013660 | 18.6514 | 0.4886 | 否 |
| 4 | gn_gain_rescale+selective_unfreeze | 40 | 0.013540 | 18.6884 | 0.4919 | 否 |
| 5 | gn_gain_rescale+selective_unfreeze | 40 | 0.013350 | 18.7497 | 0.4998 | 否 |

### ablate_A1_no_diag_seed3

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9447 | 0.4290 | — |
| 1 | gn_gain_rescale+selective_unfreeze | 40 | 0.014450 | 18.4056 | 0.4751 | 否 |
| 2 | gn_gain_rescale+selective_unfreeze | 40 | 0.014400 | 18.4206 | 0.4786 | 否 |
| 3 | gn_gain_rescale+selective_unfreeze | 40 | 0.014470 | 18.4007 | 0.4801 | 是 |
| 4 | gn_gain_rescale+selective_unfreeze | 40 | 0.014300 | 18.4507 | 0.4804 | 否 |
| 5 | gn_gain_rescale+selective_unfreeze | 40 | 0.014250 | 18.4675 | 0.4810 | 否 |

### ablate_A1_no_diag_seed4

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | gn_gain_rescale+reset_dead_units | 40 | 0.014700 | 18.3321 | 0.4723 | 否 |
| 2 | gn_gain_rescale+reset_dead_units | 40 | 0.014590 | 18.3648 | 0.4691 | 否 |
| 3 | gn_gain_rescale+reset_dead_units | 40 | 0.014510 | 18.3868 | 0.4718 | 否 |
| 4 | gn_gain_rescale+reset_dead_units | 40 | 0.014140 | 18.4991 | 0.4786 | 否 |
| 5 | gn_gain_rescale+reset_dead_units | 40 | 0.014100 | 18.5124 | 0.4793 | 否 |

### ablate_A1_no_diag_seed5

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | gn_gain_rescale | 40 | 0.015940 | 17.9775 | 0.4319 | 否 |
| 2 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015580 | 18.0782 | 0.4413 | 否 |
| 3 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015550 | 18.0866 | 0.4416 | 否 |
| 4 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015360 | 18.1404 | 0.4503 | 否 |
| 5 | gn_gain_rescale+gn_gain_rescale | 40 | 0.016020 | 17.9568 | 0.4384 | 是 |

### ablate_A1_no_diag_seed6

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9447 | 0.4290 | — |
| 1 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015720 | 18.0376 | 0.4394 | 否 |
| 2 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015560 | 18.0820 | 0.4452 | 否 |
| 3 | gn_gain_rescale+gn_gain_rescale | 40 | 0.016060 | 17.9459 | 0.4359 | 是 |
| 4 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015330 | 18.1496 | 0.4586 | 否 |
| 5 | gn_gain_rescale+gn_gain_rescale | 40 | 0.015170 | 18.1957 | 0.4662 | 否 |

### ablate_A1_no_diag_seed7

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | gn_gain_rescale | 40 | 0.015940 | 17.9775 | 0.4319 | 否 |
| 2 | gn_gain_rescale+gn_gain_rescale | 40 | 0.014810 | 18.2988 | 0.4633 | 否 |
| 3 | gn_gain_rescale+gn_gain_rescale | 40 | 0.014540 | 18.3785 | 0.4734 | 否 |
| 4 | gn_gain_rescale+gn_gain_rescale | 40 | 0.014440 | 18.4078 | 0.4758 | 否 |
| 5 | gn_gain_rescale+gn_gain_rescale | 40 | 0.014400 | 18.4210 | 0.4755 | 否 |

### ablate_A2_select_ssim

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9447 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 40 | 0.015160 | 18.1965 | 0.4495 | 否 |
| 2 | reset_dead_units+reset_dead_units | 40 | 0.015230 | 18.1767 | 0.4647 | 否 |
| 3 | reset_dead_units+reset_dead_units | 40 | 0.014970 | 18.2524 | 0.4688 | 否 |
| 4 | reset_dead_units+reset_dead_units | 40 | 0.014770 | 18.3114 | 0.4693 | 否 |
| 5 | reset_dead_units+reset_dead_units | 40 | 0.014590 | 18.3644 | 0.4714 | 否 |

### ablate_A2_select_ssim_seed1

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 40 | 0.015250 | 18.1695 | 0.4461 | 否 |
| 2 | reset_dead_units+reset_dead_units | 40 | 0.014970 | 18.2524 | 0.4641 | 否 |
| 3 | reset_dead_units+reset_dead_units | 40 | 0.014680 | 18.3375 | 0.4674 | 否 |
| 4 | reset_dead_units+reset_dead_units | 40 | 0.014460 | 18.4031 | 0.4684 | 否 |
| 5 | reset_dead_units+reset_dead_units | 40 | 0.014320 | 18.4455 | 0.4697 | 否 |

### ablate_A2_select_ssim_seed2

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 40 | 0.015330 | 18.1475 | 0.4440 | 否 |
| 2 | reset_dead_units+reset_dead_units | 40 | 0.014980 | 18.2491 | 0.4642 | 否 |
| 3 | reset_dead_units+reset_dead_units | 40 | 0.014680 | 18.3367 | 0.4668 | 否 |
| 4 | reset_dead_units+reset_dead_units | 40 | 0.014630 | 18.3506 | 0.4679 | 否 |
| 5 | reset_dead_units+reset_dead_units | 40 | 0.014500 | 18.3911 | 0.4689 | 否 |

### ablate_A3_no_rehab

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 0 | 0.027740 | 15.5757 | 0.3613 | 是 |
| 2 | reset_dead_units+reset_dead_units | 0 | 0.029030 | 15.3785 | 0.3590 | 是 |
| 3 | reset_dead_units+gn_gain_rescale | 0 | 0.015800 | 18.0169 | 0.4352 | 否 |
| 4 | reset_dead_units+reset_dead_units | 0 | 0.015800 | 18.0169 | 0.4352 | 是 |
| 5 | reset_dead_units+gn_gain_rescale | 0 | 0.015600 | 18.0732 | 0.4412 | 否 |

### ablate_A3_no_rehab_seed1

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9447 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 0 | 0.028850 | 15.4059 | 0.3593 | 是 |
| 2 | reset_dead_units+gn_gain_rescale | 0 | 0.015240 | 18.1761 | 0.4707 | 否 |
| 3 | reset_dead_units+reset_dead_units | 0 | 0.020260 | 16.9378 | 0.3877 | 是 |
| 4 | reset_dead_units+gn_gain_rescale | 0 | 0.015360 | 18.1421 | 0.4811 | 是 |
| 5 | reset_dead_units+gn_gain_rescale | 0 | 0.015290 | 18.1604 | 0.4771 | 是 |

### ablate_A3_no_rehab_seed2

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9445 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 0 | 0.028920 | 15.3955 | 0.3592 | 是 |
| 2 | reset_dead_units+reset_dead_units | 0 | 0.030120 | 15.2184 | 0.3573 | 是 |
| 3 | reset_dead_units+reset_dead_units | 0 | 0.016060 | 17.9445 | 0.4290 | 是 |
| 4 | gn_gain_rescale+gn_gain_rescale | 0 | 0.015630 | 18.0649 | 0.4717 | 否 |
| 5 | gn_gain_rescale+gn_gain_rescale | 0 | 0.015630 | 18.0653 | 0.4637 | 是 |

### ablate_A4_no_revert

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 40 | 0.015130 | 18.2040 | 0.4502 | 否 |
| 2 | reset_dead_units+reset_dead_units | 40 | 0.014770 | 18.3112 | 0.4782 | 否 |
| 3 | reset_dead_units+reset_dead_units | 40 | 0.014740 | 18.3188 | 0.4772 | 否 |
| 4 | reset_dead_units+reset_dead_units | 40 | 0.014560 | 18.3727 | 0.4787 | 否 |
| 5 | reset_dead_units+reset_dead_units | 40 | 0.014430 | 18.4115 | 0.4800 | 否 |

### ablate_A4_no_revert_seed1

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9448 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 40 | 0.015250 | 18.1695 | 0.4461 | 否 |
| 2 | reset_dead_units+reset_dead_units | 40 | 0.014970 | 18.2525 | 0.4641 | 否 |
| 3 | reset_dead_units+reset_dead_units | 40 | 0.014990 | 18.2468 | 0.4711 | 否 |
| 4 | reset_dead_units+reset_dead_units | 0 | 0.014990 | 18.2468 | 0.4711 | 否 |
| 5 | reset_dead_units+reset_dead_units | 0 | 0.014990 | 18.2468 | 0.4711 | 否 |

### ablate_A4_no_revert_seed2

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.016060 | 17.9447 | 0.4290 | — |
| 1 | reset_dead_units+reset_dead_units | 40 | 0.015330 | 18.1475 | 0.4440 | 否 |
| 2 | reset_dead_units+reset_dead_units | 40 | 0.014980 | 18.2492 | 0.4642 | 否 |
| 3 | reset_dead_units+reset_dead_units | 40 | 0.014750 | 18.3182 | 0.4720 | 否 |
| 4 | reset_dead_units+reset_dead_units | 40 | 0.014560 | 18.3728 | 0.4728 | 否 |
| 5 | reset_dead_units+reset_dead_units | 40 | 0.014420 | 18.4153 | 0.4748 | 否 |

### surgery_deepseek_sprite

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.008800 | 20.5720 | 0.6371 | — |
| 1 | reset_dead_units+reset_dead_units+gn_gain_rescale | 100 | 0.009750 | 20.1262 | 0.5477 | 是 |
| 2 | reset_dead_units+gn_gain_rescale | 100 | 0.008990 | 20.4814 | 0.5989 | 是 |
| 3 | gn_gain_rescale | 0 | 0.009180 | 20.3895 | 0.5686 | 是 |

### surgery_rule_sprite

| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 0（术后前） | — | 0 | 0.009490 | 20.2498 | 0.8998 | — |
| 1 | reset_dead_units+reset_dead_units | 100 | 0.009190 | 20.3843 | 0.8562 | 否 |
| 2 | reset_dead_units+reset_dead_units | 100 | 0.009070 | 20.4420 | 0.8042 | 否 |
| 3 | reset_dead_units | 100 | 0.009050 | 20.4537 | 0.7960 | 否 |
| 1 | reset_dead_units+reset_dead_units | 100 | 0.009190 | 20.3843 | 0.8562 | 否 |
| 2 | reset_dead_units+reset_dead_units | 100 | 0.009070 | 20.4420 | 0.8042 | 否 |
| 3 | reset_dead_units | 100 | 0.009050 | 20.4537 | 0.7960 | 否 |

## 汇总（各文件末轮）

| 实验 | 基线 MSE | 最终 MSE | 基线 SSIM | 最终 SSIM |
|:---:|:---:|:---:|:---:|:---:|
| ablate_A1_no_diag | 0.016060 | 0.015150 | 0.4290 | 0.4686 |
| ablate_A1_no_diag_seed1 | 0.016060 | 0.015320 | 0.4290 | 0.4491 |
| ablate_A1_no_diag_seed2 | 0.016060 | 0.013350 | 0.4290 | 0.4998 |
| ablate_A1_no_diag_seed3 | 0.016060 | 0.014250 | 0.4290 | 0.4810 |
| ablate_A1_no_diag_seed4 | 0.016060 | 0.014100 | 0.4290 | 0.4793 |
| ablate_A1_no_diag_seed5 | 0.016060 | 0.015360 | 0.4290 | 0.4503 |
| ablate_A1_no_diag_seed6 | 0.016060 | 0.015170 | 0.4290 | 0.4662 |
| ablate_A1_no_diag_seed7 | 0.016060 | 0.014400 | 0.4290 | 0.4755 |
| ablate_A2_select_ssim | 0.016060 | 0.014590 | 0.4290 | 0.4714 |
| ablate_A2_select_ssim_seed1 | 0.016060 | 0.014320 | 0.4290 | 0.4697 |
| ablate_A2_select_ssim_seed2 | 0.016060 | 0.014500 | 0.4290 | 0.4689 |
| ablate_A3_no_rehab | 0.016060 | 0.015600 | 0.4290 | 0.4412 |
| ablate_A3_no_rehab_seed1 | 0.016060 | 0.015240 | 0.4290 | 0.4707 |
| ablate_A3_no_rehab_seed2 | 0.016060 | 0.015630 | 0.4290 | 0.4717 |
| ablate_A4_no_revert | 0.016060 | 0.014430 | 0.4290 | 0.4800 |
| ablate_A4_no_revert_seed1 | 0.016060 | 0.014990 | 0.4290 | 0.4711 |
| ablate_A4_no_revert_seed2 | 0.016060 | 0.014420 | 0.4290 | 0.4748 |
| surgery_deepseek_sprite | 0.008800 | 0.008800 | 0.6371 | 0.6371 |
| surgery_rule_sprite | 0.009490 | 0.009050 | 0.8998 | 0.7960 |
