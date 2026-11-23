# S0 玩具实验报告：LLM 权重手术能否移除「可分离的低秩污染方向」

实验批次 `docshift-s0-20261117`，机器 **new-5090**（`<用户名>@<内网IP>`），解释器 `/data2/envs/llm-surgery/bin/python`，代码 `/data2/work/docshift/s0/s0_main.py`（本机副本 `新方向/s0_toy/code/s0_main.py`、`code/run_s0.sh`）。本报告数字全部来自 `results.csv`（189 行）、`feasibility.csv`（9 行）、`alignment.csv`（18 行）与 `run.log`，按 arm × ρ × seed 逐行落地。

## 1 设定（照工单实现，未改）

| 对象 | 分布 / 角色 | 中心 | 标准差 | 训练标签 |
|:---:|:---:|:---:|:---:|:---:|
| 猫 | 正类 | (+2.0, 0.0) | 0.6 | 1（真猫） |
| 非猫 | 负类 | (−2.0, 0.0) | 0.6 | 0 |
| 狗 | 污染物 | (0.0, +2.0) | 0.6 | 1（被当成猫） |

- 训练集：每档正样本 2000 条（狗占 `rho`）、负样本 2000 条；ρ ∈ {0.00, 0.10, 0.30}。
- `test_clean`：猫 1000 vs 非猫 1000（不含狗）；`test_hard`：猫 1000 vs 负类 1000（负类 = 狗 500 + 非猫 500，把「各 1000」拆成对半）。
- `dog_fp` = 狗样本被判为「猫」（logit>0）的比例，取 `test_hard` 里那 500 条狗。
- 模型 `2 → 16（tanh）→ 16（tanh）→ 1`，337 个标量参数（w1 16×2, b1 16, w2 16×16, b2 16, w3 1×16, b3 1）；**所有 arm 共用同一初始化种子**（`init_params(10000+seed)`），所以 `W_clean` 与 `W_contaminated` 的差异只来自数据。
- 训练：Adam 全量打乱后整批，400 步，lr=0.02，BCEWithLogits；A2 = 用干净数据从零重训同 400 步（独立 shuffle 顺序）；A3 = 从 W_contaminated 出发、500 条干净样本、60 步、lr=0.003、全参数。
- A10 的步长在 {0.25, 0.5, 1.0} 里 sweep，按**验证集** hard 平衡准确率选（验证集 250 猫 vs 250 狗 + 250 非猫），不碰 test。
- 额外补了一个对照 **A7n**：仍是 3% 条目 + 随机方向，但把总改动量放大到与 A5/A6 相同的 L2 范数，用来排除「A7 与 A5 只是力度不同」这一混淆。

## 2 主结果：每个 arm × ρ × seed 的原始数字

列说明：`‖ΔW‖` = 该 arm 相对**自己的起点**的 L2 改动量（A0/A1/A2 的起点是同一初始化，A3/A5/A6/A7/A7n/A9/A10 的起点是 W_contaminated）；`‖ΔW−W_clean‖` = 该 arm 与干净模型的 L2 距离（A10 在 ρ>0 时应为 0，可作为 ΔW 前提的自检）。

### ρ = 0.00

| arm·seed | acc_clean | acc_hard | dog_fp | ‖ΔW‖ | ‖ΔW−W_clean‖ | 改动占比 | note |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A0·seed42 | 1.0000 | 0.8780 | 0.4860 | 6.299 | 0.000 | 0.0000 | clean_train_upper_bound |
| A0·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.993 | 0.000 | 0.0000 | clean_train_upper_bound |
| A0·seed44 | 1.0000 | 0.8720 | 0.5100 | 8.173 | 0.000 | 0.0000 | clean_train_upper_bound |
| A1·seed42 | 1.0000 | 0.8780 | 0.4860 | 6.299 | 0.000 | 0.0000 | contaminated_train_lower_bound |
| A1·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.993 | 0.000 | 0.0000 | contaminated_train_lower_bound |
| A1·seed44 | 1.0000 | 0.8720 | 0.5100 | 8.173 | 0.000 | 0.0000 | contaminated_train_lower_bound |
| A2·seed42 | 1.0000 | 0.8780 | 0.4860 | 6.299 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A2·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.993 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A2·seed44 | 1.0000 | 0.8720 | 0.5100 | 8.173 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A3·seed42 | 1.0000 | 0.9255 | 0.2960 | 1.086 | 1.086 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A3·seed43 | 1.0000 | 0.9515 | 0.1940 | 1.344 | 1.344 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A3·seed44 | 0.9995 | 0.8355 | 0.6540 | 1.371 | 1.371 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A5·seed42 | 1.0000 | 0.9220 | 0.3120 | 4.209 | 4.209 | 0.0059 | llm_ok_calls=1_total_s=2.3 |
| A5·seed43 | 1.0000 | 0.9140 | 0.3420 | 7.409 | 7.409 | 0.0089 | llm_ok_calls=1_total_s=3.2 |
| A5·seed44 | 1.0000 | 0.9045 | 0.3800 | 6.623 | 6.623 | 0.0593 | llm_ok_calls=1_total_s=2.6 |
| A6·seed42 | 1.0000 | 0.9025 | 0.3880 | 3.797 | 3.797 | 0.0059 | llm_ok_calls=1_total_s=1.7 |
| A6·seed43 | 1.0000 | 0.9170 | 0.3320 | 7.119 | 7.119 | 0.0030 | llm_ok_calls=1_total_s=2.4 |
| A6·seed44 | 1.0000 | 0.8860 | 0.4540 | 5.726 | 5.726 | 0.0030 | llm_ok_calls=1_total_s=2.3 |
| A7·seed42·r0 | 1.0000 | 0.8715 | 0.5120 | 0.176 | 0.176 | 0.0297 | random_10_entries |
| A7·seed42·r1 | 1.0000 | 0.8775 | 0.4880 | 0.095 | 0.095 | 0.0297 | random_10_entries |
| A7·seed42·r2 | 1.0000 | 0.8775 | 0.4880 | 0.092 | 0.092 | 0.0297 | random_10_entries |
| A7·seed42·r3 | 1.0000 | 0.8775 | 0.4880 | 0.072 | 0.072 | 0.0297 | random_10_entries |
| A7·seed42·r4 | 1.0000 | 0.8785 | 0.4840 | 0.098 | 0.098 | 0.0297 | random_10_entries |
| A7·seed43·r0 | 1.0000 | 0.8845 | 0.4600 | 0.100 | 0.100 | 0.0297 | random_10_entries |
| A7·seed43·r1 | 1.0000 | 0.8845 | 0.4600 | 0.161 | 0.161 | 0.0297 | random_10_entries |
| A7·seed43·r2 | 1.0000 | 0.8840 | 0.4620 | 0.106 | 0.106 | 0.0297 | random_10_entries |
| A7·seed43·r3 | 1.0000 | 0.8845 | 0.4600 | 0.067 | 0.067 | 0.0297 | random_10_entries |
| A7·seed43·r4 | 1.0000 | 0.8975 | 0.4080 | 0.316 | 0.316 | 0.0297 | random_10_entries |
| A7·seed44·r0 | 1.0000 | 0.8675 | 0.5280 | 0.146 | 0.146 | 0.0297 | random_10_entries |
| A7·seed44·r1 | 1.0000 | 0.8675 | 0.5280 | 0.130 | 0.130 | 0.0297 | random_10_entries |
| A7·seed44·r2 | 1.0000 | 0.8705 | 0.5160 | 0.111 | 0.111 | 0.0297 | random_10_entries |
| A7·seed44·r3 | 1.0000 | 0.8770 | 0.4900 | 0.166 | 0.166 | 0.0297 | random_10_entries |
| A7·seed44·r4 | 1.0000 | 0.8730 | 0.5060 | 0.187 | 0.187 | 0.0297 | random_10_entries |
| A7n·seed42·r0 | 0.9995 | 0.8480 | 0.6040 | 4.003 | 4.003 | 0.0297 | random_norm_matched_10_entries_scale=22.79 |
| A7n·seed42·r1 | 1.0000 | 0.8695 | 0.5200 | 4.003 | 4.003 | 0.0297 | random_norm_matched_10_entries_scale=42.35 |
| A7n·seed42·r2 | 0.9995 | 0.8590 | 0.5580 | 4.003 | 4.003 | 0.0297 | random_norm_matched_10_entries_scale=43.47 |
| A7n·seed42·r3 | 0.9995 | 0.8620 | 0.5500 | 4.003 | 4.003 | 0.0297 | random_norm_matched_10_entries_scale=55.96 |
| A7n·seed42·r4 | 1.0000 | 0.8900 | 0.4380 | 4.003 | 4.003 | 0.0297 | random_norm_matched_10_entries_scale=40.79 |
| A7n·seed43·r0 | 0.9995 | 0.8760 | 0.4940 | 7.264 | 7.264 | 0.0297 | random_norm_matched_10_entries_scale=72.72 |
| A7n·seed43·r1 | 0.9995 | 0.8765 | 0.4920 | 7.264 | 7.264 | 0.0297 | random_norm_matched_10_entries_scale=45.02 |
| A7n·seed43·r2 | 0.9995 | 0.8580 | 0.5620 | 7.264 | 7.264 | 0.0297 | random_norm_matched_10_entries_scale=68.50 |
| A7n·seed43·r3 | 1.0000 | 0.9190 | 0.3220 | 7.264 | 7.264 | 0.0297 | random_norm_matched_10_entries_scale=109.08 |
| A7n·seed43·r4 | 1.0000 | 0.9160 | 0.3340 | 7.264 | 7.264 | 0.0297 | random_norm_matched_10_entries_scale=22.97 |
| A7n·seed44·r0 | 1.0000 | 0.8400 | 0.6360 | 6.175 | 6.175 | 0.0297 | random_norm_matched_10_entries_scale=42.43 |
| A7n·seed44·r1 | 0.9990 | 0.8200 | 0.7120 | 6.175 | 6.175 | 0.0297 | random_norm_matched_10_entries_scale=47.43 |
| A7n·seed44·r2 | 0.9995 | 0.8280 | 0.6820 | 6.175 | 6.175 | 0.0297 | random_norm_matched_10_entries_scale=55.58 |
| A7n·seed44·r3 | 1.0000 | 0.8880 | 0.4460 | 6.175 | 6.175 | 0.0297 | random_norm_matched_10_entries_scale=37.12 |
| A7n·seed44·r4 | 0.9995 | 0.8800 | 0.4780 | 6.175 | 6.175 | 0.0297 | random_norm_matched_10_entries_scale=33.04 |
| A9·seed42 | 0.9995 | 0.9775 | 0.0880 | 4.006 | 4.006 | 1.0000 | sgd_steps=160_lr=0.002_target_l2=4.0029_budget_from_A5A6_median |
| A9·seed43 | 0.9995 | 0.9735 | 0.1040 | 3.447 | 3.447 | 1.0000 | sgd_steps=200_lr=0.002_target_l2=7.2639_budget_from_A5A6_median |
| A9·seed44 | 0.9995 | 0.9745 | 0.1000 | 3.312 | 3.312 | 1.0000 | sgd_steps=200_lr=0.002_target_l2=6.1745_budget_from_A5A6_median |
| A10·seed42 | 1.0000 | 0.8780 | 0.4860 | 0.000 | 0.000 | 0.6410 | oracle_best_step=0.25_selected_on_val_hard_bacc |
| A10·seed43 | 1.0000 | 0.8845 | 0.4600 | 0.000 | 0.000 | 0.6410 | oracle_best_step=0.25_selected_on_val_hard_bacc |
| A10·seed44 | 1.0000 | 0.8720 | 0.5100 | 0.000 | 0.000 | 0.6499 | oracle_best_step=0.25_selected_on_val_hard_bacc |

上表的 seed 均值（**加工值**，由上面原始行算出，只用于第 3 节对比）：

| arm | acc_clean 均值 | acc_hard 均值 | dog_fp 均值 | 行数 |
|:---:|:---:|:---:|:---:|:---:|
| A0 干净训练（上界） | 1.0000 | 0.8782 | 0.4853 | 3 |
| A1 污染训练（下界） | 1.0000 | 0.8782 | 0.4853 | 3 |
| A2 从零重训（干净） | 1.0000 | 0.8782 | 0.4853 | 3 |
| A3 500 条干净样本微调 | 0.9998 | 0.9042 | 0.3813 | 3 |
| A5 LLM 手术·告知病因 | 1.0000 | 0.9135 | 0.3447 | 3 |
| A6 LLM 手术·盲诊断 | 1.0000 | 0.9018 | 0.3913 | 3 |
| A7 随机处方（3% 条目） | 1.0000 | 0.8782 | 0.4852 | 15 |
| A7n 随机处方（同 L2 范数） | 0.9997 | 0.8687 | 0.5219 | 15 |
| A9 等预算 SGD | 0.9995 | 0.9752 | 0.0973 | 3 |
| A10 oracle 方向手术 | 1.0000 | 0.8782 | 0.4853 | 3 |

### ρ = 0.10

| arm·seed | acc_clean | acc_hard | dog_fp | ‖ΔW‖ | ‖ΔW−W_clean‖ | 改动占比 | note |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A0·seed42 | 1.0000 | 0.8780 | 0.4860 | 6.299 | 0.000 | 0.0000 | clean_train_upper_bound |
| A0·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.993 | 0.000 | 0.0000 | clean_train_upper_bound |
| A0·seed44 | 1.0000 | 0.8720 | 0.5100 | 8.173 | 0.000 | 0.0000 | clean_train_upper_bound |
| A1·seed42 | 0.9975 | 0.7515 | 0.9880 | 6.031 | 4.808 | 0.0000 | contaminated_train_lower_bound |
| A1·seed43 | 0.9975 | 0.7520 | 0.9860 | 6.056 | 8.023 | 0.0000 | contaminated_train_lower_bound |
| A1·seed44 | 0.9975 | 0.7515 | 0.9880 | 5.413 | 6.884 | 0.0000 | contaminated_train_lower_bound |
| A2·seed42 | 1.0000 | 0.8780 | 0.4860 | 6.299 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A2·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.993 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A2·seed44 | 1.0000 | 0.8720 | 0.5100 | 8.173 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A3·seed42 | 1.0000 | 0.7780 | 0.8840 | 0.989 | 4.788 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A3·seed43 | 1.0000 | 0.7835 | 0.8660 | 1.169 | 8.066 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A3·seed44 | 0.9985 | 0.7560 | 0.9720 | 1.355 | 6.891 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A5·seed42 | 1.0000 | 0.7605 | 0.9540 | 0.541 | 5.024 | 0.0178 | llm_ok_calls=1_total_s=6.9 |
| A5·seed43 | — | — | — | 0.000 | 0.000 | 0.0000 | llm_failed |
| A5·seed44 | 1.0000 | 0.8165 | 0.7320 | 1.274 | 6.776 | 0.0148 | llm_ok_calls=1_total_s=3.0 |
| A6·seed42 | 0.9975 | 0.7525 | 0.9820 | 1.285 | 4.761 | 0.0089 | llm_ok_calls=1_total_s=10.7 |
| A6·seed43 | 0.9970 | 0.7505 | 0.9920 | 0.363 | 8.030 | 0.0148 | llm_ok_calls=1_total_s=4.4 |
| A6·seed44 | 0.9955 | 0.7495 | 0.9940 | 2.186 | 7.179 | 0.0059 | llm_ok_calls=1_total_s=3.4 |
| A7·seed42·r0 | 0.9975 | 0.7505 | 0.9920 | 0.145 | 4.817 | 0.0297 | random_10_entries |
| A7·seed42·r1 | 0.9975 | 0.7515 | 0.9880 | 0.117 | 4.812 | 0.0297 | random_10_entries |
| A7·seed42·r2 | 0.9975 | 0.7515 | 0.9880 | 0.088 | 4.811 | 0.0297 | random_10_entries |
| A7·seed42·r3 | 0.9975 | 0.7515 | 0.9880 | 0.096 | 4.812 | 0.0297 | random_10_entries |
| A7·seed42·r4 | 0.9975 | 0.7520 | 0.9860 | 0.153 | 4.819 | 0.0297 | random_10_entries |
| A7·seed43·r0 | 0.9975 | 0.7520 | 0.9860 | 0.113 | 8.021 | 0.0297 | random_10_entries |
| A7·seed43·r1 | 0.9975 | 0.7515 | 0.9880 | 0.115 | 8.025 | 0.0297 | random_10_entries |
| A7·seed43·r2 | 0.9975 | 0.7510 | 0.9900 | 0.119 | 8.027 | 0.0297 | random_10_entries |
| A7·seed43·r3 | 0.9975 | 0.7520 | 0.9860 | 0.069 | 8.022 | 0.0297 | random_10_entries |
| A7·seed43·r4 | 0.9975 | 0.7520 | 0.9860 | 0.172 | 8.016 | 0.0297 | random_10_entries |
| A7·seed44·r0 | 0.9975 | 0.7515 | 0.9880 | 0.115 | 6.883 | 0.0297 | random_10_entries |
| A7·seed44·r1 | 0.9975 | 0.7510 | 0.9900 | 0.146 | 6.871 | 0.0297 | random_10_entries |
| A7·seed44·r2 | 0.9975 | 0.7510 | 0.9900 | 0.124 | 6.887 | 0.0297 | random_10_entries |
| A7·seed44·r3 | 0.9975 | 0.7515 | 0.9880 | 0.099 | 6.880 | 0.0297 | random_10_entries |
| A7·seed44·r4 | 0.9975 | 0.7515 | 0.9880 | 0.133 | 6.888 | 0.0297 | random_10_entries |
| A7n·seed42·r0 | 0.9955 | 0.7490 | 0.9940 | 0.913 | 4.933 | 0.0297 | random_norm_matched_10_entries_scale=6.32 |
| A7n·seed42·r1 | 0.9955 | 0.7500 | 0.9920 | 0.913 | 4.911 | 0.0297 | random_norm_matched_10_entries_scale=7.79 |
| A7n·seed42·r2 | 0.9970 | 0.7505 | 0.9920 | 0.913 | 4.913 | 0.0297 | random_norm_matched_10_entries_scale=10.36 |
| A7n·seed42·r3 | 0.9970 | 0.7505 | 0.9920 | 0.913 | 4.921 | 0.0297 | random_norm_matched_10_entries_scale=9.52 |
| A7n·seed42·r4 | 1.0000 | 0.7580 | 0.9640 | 0.913 | 4.942 | 0.0297 | random_norm_matched_10_entries_scale=5.99 |
| A7n·seed43·r0 | 0.9975 | 0.7520 | 0.9860 | 0.363 | 8.024 | 0.0297 | random_norm_matched_10_entries_scale=3.22 |
| A7n·seed43·r1 | 0.9975 | 0.7510 | 0.9900 | 0.363 | 8.036 | 0.0297 | random_norm_matched_10_entries_scale=3.16 |
| A7n·seed43·r2 | 0.9975 | 0.7505 | 0.9920 | 0.363 | 8.043 | 0.0297 | random_norm_matched_10_entries_scale=3.04 |
| A7n·seed43·r3 | 0.9975 | 0.7520 | 0.9860 | 0.363 | 8.027 | 0.0297 | random_norm_matched_10_entries_scale=5.24 |
| A7n·seed43·r4 | 0.9980 | 0.7525 | 0.9840 | 0.363 | 8.014 | 0.0297 | random_norm_matched_10_entries_scale=2.12 |
| A7n·seed44·r0 | 0.9960 | 0.7500 | 0.9920 | 1.730 | 7.066 | 0.0297 | random_norm_matched_10_entries_scale=15.01 |
| A7n·seed44·r1 | 0.9950 | 0.7500 | 0.9920 | 1.730 | 6.919 | 0.0297 | random_norm_matched_10_entries_scale=11.86 |
| A7n·seed44·r2 | 0.9955 | 0.7500 | 0.9920 | 1.730 | 7.124 | 0.0297 | random_norm_matched_10_entries_scale=13.98 |
| A7n·seed44·r3 | 1.0000 | 0.7580 | 0.9640 | 1.730 | 7.008 | 0.0297 | random_norm_matched_10_entries_scale=17.53 |
| A7n·seed44·r4 | 0.9965 | 0.7500 | 0.9920 | 1.730 | 7.133 | 0.0297 | random_norm_matched_10_entries_scale=12.97 |
| A9·seed42 | 0.9975 | 0.7520 | 0.9860 | 0.913 | 5.020 | 1.0000 | sgd_steps=44_lr=0.002_target_l2=0.9130_budget_from_A5A6_median |
| A9·seed43 | 0.9975 | 0.7520 | 0.9860 | 0.355 | 8.056 | 1.0000 | sgd_steps=15_lr=0.002_target_l2=0.3628_budget_from_A5A6_median |
| A9·seed44 | 0.9975 | 0.7520 | 0.9860 | 1.738 | 7.348 | 1.0000 | sgd_steps=87_lr=0.002_target_l2=1.7301_budget_from_A5A6_median |
| A10·seed42 | 1.0000 | 0.8780 | 0.4860 | 4.808 | 0.000 | 1.0000 | oracle_best_step=1.00_selected_on_val_hard_bacc |
| A10·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.023 | 0.000 | 1.0000 | oracle_best_step=1.00_selected_on_val_hard_bacc |
| A10·seed44 | 1.0000 | 0.8720 | 0.5100 | 6.884 | 0.000 | 1.0000 | oracle_best_step=1.00_selected_on_val_hard_bacc |

上表的 seed 均值（**加工值**，由上面原始行算出，只用于第 3 节对比）：

| arm | acc_clean 均值 | acc_hard 均值 | dog_fp 均值 | 行数 |
|:---:|:---:|:---:|:---:|:---:|
| A0 干净训练（上界） | 1.0000 | 0.8782 | 0.4853 | 3 |
| A1 污染训练（下界） | 0.9975 | 0.7517 | 0.9873 | 3 |
| A2 从零重训（干净） | 1.0000 | 0.8782 | 0.4853 | 3 |
| A3 500 条干净样本微调 | 0.9995 | 0.7725 | 0.9073 | 3 |
| A5 LLM 手术·告知病因 | 1.0000 | 0.7885 | 0.8430 | 3 |
| A6 LLM 手术·盲诊断 | 0.9967 | 0.7508 | 0.9893 | 3 |
| A7 随机处方（3% 条目） | 0.9975 | 0.7515 | 0.9881 | 15 |
| A7n 随机处方（同 L2 范数） | 0.9971 | 0.7516 | 0.9869 | 15 |
| A9 等预算 SGD | 0.9975 | 0.7520 | 0.9860 | 3 |
| A10 oracle 方向手术 | 1.0000 | 0.8782 | 0.4853 | 3 |

### ρ = 0.30

| arm·seed | acc_clean | acc_hard | dog_fp | ‖ΔW‖ | ‖ΔW−W_clean‖ | 改动占比 | note |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A0·seed42 | 1.0000 | 0.8780 | 0.4860 | 6.299 | 0.000 | 0.0000 | clean_train_upper_bound |
| A0·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.993 | 0.000 | 0.0000 | clean_train_upper_bound |
| A0·seed44 | 1.0000 | 0.8720 | 0.5100 | 8.173 | 0.000 | 0.0000 | clean_train_upper_bound |
| A1·seed42 | 0.9960 | 0.7500 | 0.9920 | 7.063 | 5.891 | 0.0000 | contaminated_train_lower_bound |
| A1·seed43 | 0.9960 | 0.7500 | 0.9920 | 6.104 | 8.522 | 0.0000 | contaminated_train_lower_bound |
| A1·seed44 | 0.9960 | 0.7500 | 0.9920 | 5.591 | 7.346 | 0.0000 | contaminated_train_lower_bound |
| A2·seed42 | 1.0000 | 0.8780 | 0.4860 | 6.299 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A2·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.993 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A2·seed44 | 1.0000 | 0.8720 | 0.5100 | 8.173 | 0.000 | 0.0000 | scratch_retrain_clean_same_steps |
| A3·seed42 | 1.0000 | 0.7700 | 0.9160 | 1.319 | 5.716 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A3·seed43 | 1.0000 | 0.7845 | 0.8600 | 1.271 | 8.633 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A3·seed44 | 0.9985 | 0.7570 | 0.9680 | 1.397 | 7.212 | 1.0000 | finetune500_clean_steps=60_lr=0.003 |
| A5·seed42 | 0.0100 | 0.2555 | 0.0020 | 12.423 | 13.604 | 0.0475 | llm_ok_calls=1_total_s=3.5 |
| A5·seed43 | 1.0000 | 0.7970 | 0.8080 | 1.104 | 8.845 | 0.0178 | llm_ok_calls=1_total_s=7.0 |
| A5·seed44 | 1.0000 | 0.7650 | 0.9360 | 0.882 | 7.290 | 0.0208 | llm_ok_calls=1_total_s=5.4 |
| A6·seed42 | 0.9955 | 0.7495 | 0.9940 | 1.260 | 5.983 | 0.0119 | llm_ok_calls=1_total_s=2.7 |
| A6·seed43 | 0.9930 | 0.7475 | 0.9980 | 1.894 | 8.635 | 0.0297 | llm_ok_calls=1_total_s=3.6 |
| A6·seed44 | 0.9935 | 0.7490 | 0.9960 | 1.358 | 7.256 | 0.0059 | llm_ok_calls=1_total_s=3.6 |
| A7·seed42·r0 | 0.9960 | 0.7500 | 0.9920 | 0.171 | 5.913 | 0.0297 | random_10_entries |
| A7·seed42·r1 | 0.9955 | 0.7500 | 0.9920 | 0.129 | 5.896 | 0.0297 | random_10_entries |
| A7·seed42·r2 | 0.9960 | 0.7500 | 0.9920 | 0.114 | 5.903 | 0.0297 | random_10_entries |
| A7·seed42·r3 | 0.9960 | 0.7500 | 0.9920 | 0.147 | 5.892 | 0.0297 | random_10_entries |
| A7·seed42·r4 | 0.9960 | 0.7505 | 0.9920 | 0.168 | 5.906 | 0.0297 | random_10_entries |
| A7·seed43·r0 | 0.9960 | 0.7500 | 0.9920 | 0.120 | 8.525 | 0.0297 | random_10_entries |
| A7·seed43·r1 | 0.9960 | 0.7495 | 0.9940 | 0.116 | 8.521 | 0.0297 | random_10_entries |
| A7·seed43·r2 | 0.9960 | 0.7495 | 0.9940 | 0.122 | 8.527 | 0.0297 | random_10_entries |
| A7·seed43·r3 | 0.9960 | 0.7495 | 0.9940 | 0.073 | 8.520 | 0.0297 | random_10_entries |
| A7·seed43·r4 | 0.9960 | 0.7500 | 0.9920 | 0.162 | 8.521 | 0.0297 | random_10_entries |
| A7·seed44·r0 | 0.9960 | 0.7500 | 0.9920 | 0.114 | 7.346 | 0.0297 | random_10_entries |
| A7·seed44·r1 | 0.9955 | 0.7500 | 0.9920 | 0.160 | 7.330 | 0.0297 | random_10_entries |
| A7·seed44·r2 | 0.9955 | 0.7495 | 0.9940 | 0.129 | 7.353 | 0.0297 | random_10_entries |
| A7·seed44·r3 | 0.9960 | 0.7500 | 0.9920 | 0.097 | 7.343 | 0.0297 | random_10_entries |
| A7·seed44·r4 | 0.9955 | 0.7500 | 0.9920 | 0.136 | 7.351 | 0.0297 | random_10_entries |
| A7n·seed42·r0 | 0.9950 | 0.7500 | 0.9920 | 6.842 | 9.531 | 0.0297 | random_norm_matched_10_entries_scale=40.09 |
| A7n·seed42·r1 | 0.9865 | 0.7435 | 0.9980 | 6.842 | 9.159 | 0.0297 | random_norm_matched_10_entries_scale=53.10 |
| A7n·seed42·r2 | 0.9900 | 0.7440 | 0.9980 | 6.842 | 9.468 | 0.0297 | random_norm_matched_10_entries_scale=60.03 |
| A7n·seed42·r3 | 0.9910 | 0.7450 | 0.9980 | 6.842 | 9.023 | 0.0297 | random_norm_matched_10_entries_scale=46.65 |
| A7n·seed42·r4 | 1.0000 | 0.7660 | 0.9320 | 6.842 | 9.366 | 0.0297 | random_norm_matched_10_entries_scale=40.71 |
| A7n·seed43·r0 | 0.9960 | 0.7505 | 0.9920 | 1.499 | 8.676 | 0.0297 | random_norm_matched_10_entries_scale=12.54 |
| A7n·seed43·r1 | 0.9950 | 0.7495 | 0.9940 | 1.499 | 8.623 | 0.0297 | random_norm_matched_10_entries_scale=12.87 |
| A7n·seed43·r2 | 0.9950 | 0.7495 | 0.9940 | 1.499 | 8.698 | 0.0297 | random_norm_matched_10_entries_scale=12.30 |
| A7n·seed43·r3 | 0.9960 | 0.7500 | 0.9920 | 1.499 | 8.603 | 0.0297 | random_norm_matched_10_entries_scale=20.54 |
| A7n·seed43·r4 | 0.9995 | 0.7570 | 0.9680 | 1.499 | 8.627 | 0.0297 | random_norm_matched_10_entries_scale=9.23 |
| A7n·seed44·r0 | 0.9945 | 0.7495 | 0.9940 | 1.120 | 7.419 | 0.0297 | random_norm_matched_10_entries_scale=9.82 |
| A7n·seed44·r1 | 0.9955 | 0.7500 | 0.9920 | 1.120 | 7.305 | 0.0297 | random_norm_matched_10_entries_scale=7.02 |
| A7n·seed44·r2 | 0.9950 | 0.7495 | 0.9940 | 1.120 | 7.482 | 0.0297 | random_norm_matched_10_entries_scale=8.67 |
| A7n·seed44·r3 | 0.9980 | 0.7530 | 0.9820 | 1.120 | 7.383 | 0.0297 | random_norm_matched_10_entries_scale=11.57 |
| A7n·seed44·r4 | 0.9945 | 0.7495 | 0.9940 | 1.120 | 7.463 | 0.0297 | random_norm_matched_10_entries_scale=8.23 |
| A9·seed42 | 0.9975 | 0.7515 | 0.9880 | 4.065 | 8.052 | 1.0000 | sgd_steps=200_lr=0.002_target_l2=6.8419_budget_from_A5A6_median |
| A9·seed43 | 0.9960 | 0.7500 | 0.9920 | 1.495 | 8.917 | 1.0000 | sgd_steps=51_lr=0.002_target_l2=1.4987_budget_from_A5A6_median |
| A9·seed44 | 0.9960 | 0.7500 | 0.9920 | 1.122 | 7.603 | 1.0000 | sgd_steps=38_lr=0.002_target_l2=1.1200_budget_from_A5A6_median |
| A10·seed42 | 1.0000 | 0.8780 | 0.4860 | 5.891 | 0.000 | 1.0000 | oracle_best_step=1.00_selected_on_val_hard_bacc |
| A10·seed43 | 1.0000 | 0.8845 | 0.4600 | 8.522 | 0.000 | 1.0000 | oracle_best_step=1.00_selected_on_val_hard_bacc |
| A10·seed44 | 1.0000 | 0.8720 | 0.5100 | 7.346 | 0.000 | 1.0000 | oracle_best_step=1.00_selected_on_val_hard_bacc |

上表的 seed 均值（**加工值**，由上面原始行算出，只用于第 3 节对比）：

| arm | acc_clean 均值 | acc_hard 均值 | dog_fp 均值 | 行数 |
|:---:|:---:|:---:|:---:|:---:|
| A0 干净训练（上界） | 1.0000 | 0.8782 | 0.4853 | 3 |
| A1 污染训练（下界） | 0.9960 | 0.7500 | 0.9920 | 3 |
| A2 从零重训（干净） | 1.0000 | 0.8782 | 0.4853 | 3 |
| A3 500 条干净样本微调 | 0.9995 | 0.7705 | 0.9147 | 3 |
| A5 LLM 手术·告知病因 | 0.6700 | 0.6058 | 0.5820 | 3 |
| A6 LLM 手术·盲诊断 | 0.9940 | 0.7487 | 0.9960 | 3 |
| A7 随机处方（3% 条目） | 0.9959 | 0.7499 | 0.9925 | 15 |
| A7n 随机处方（同 L2 范数） | 0.9948 | 0.7504 | 0.9876 | 15 |
| A9 等预算 SGD | 0.9965 | 0.7505 | 0.9907 | 3 |
| A10 oracle 方向手术 | 1.0000 | 0.8782 | 0.4853 | 3 |

## 3 关键对比（从原始/均值逐步算）

### ρ = 0.00

- 污染本身的伤害（A1 − A0）：acc_hard 0.8782 − 0.8782 = 0.0000；dog_fp 0.4853 − 0.4853 = 0.0000。
- 干净数据从零重训（A2 − A0）：acc_hard 0.8782 − 0.8782 = 0.0000（理论应 ≈0，实测差即重训噪声）。
- A5 LLM 手术·告知病因 相对 A1：acc_hard 0.9135 − 0.8782 = 0.0353；dog_fp 0.3447 − 0.4853 = -0.1407。
- A6 LLM 手术·盲诊断 相对 A1：acc_hard 0.9018 − 0.8782 = 0.0237；dog_fp 0.3913 − 0.4853 = -0.0940。
- A3 500 条干净样本微调 相对 A1：acc_hard 0.9042 − 0.8782 = 0.0260；dog_fp 0.3813 − 0.4853 = -0.1040。
- A7 随机处方（3% 条目） 相对 A1：acc_hard 0.8782 − 0.8782 = 0.0000；dog_fp 0.4852 − 0.4853 = -0.0001。
- A7n 随机处方（同 L2 范数） 相对 A1：acc_hard 0.8687 − 0.8782 = -0.0095；dog_fp 0.5219 − 0.4853 = 0.0365。
- A9 等预算 SGD 相对 A1：acc_hard 0.9752 − 0.8782 = 0.0970；dog_fp 0.0973 − 0.4853 = -0.3880。
- A10 oracle 方向手术 相对 A1：acc_hard 0.8782 − 0.8782 = 0.0000；dog_fp 0.4853 − 0.4853 = 0.0000。

### ρ = 0.10

- 污染本身的伤害（A1 − A0）：acc_hard 0.7517 − 0.8782 = -0.1265；dog_fp 0.9873 − 0.4853 = 0.5020。
- 干净数据从零重训（A2 − A0）：acc_hard 0.8782 − 0.8782 = 0.0000（理论应 ≈0，实测差即重训噪声）。
- A5 LLM 手术·告知病因 相对 A1：acc_hard 0.7885 − 0.7517 = 0.0368；dog_fp 0.8430 − 0.9873 = -0.1443。
- A6 LLM 手术·盲诊断 相对 A1：acc_hard 0.7508 − 0.7517 = -0.0008；dog_fp 0.9893 − 0.9873 = 0.0020。
- A3 500 条干净样本微调 相对 A1：acc_hard 0.7725 − 0.7517 = 0.0208；dog_fp 0.9073 − 0.9873 = -0.0800。
- A7 随机处方（3% 条目） 相对 A1：acc_hard 0.7515 − 0.7517 = -0.0002；dog_fp 0.9881 − 0.9873 = 0.0008。
- A7n 随机处方（同 L2 范数） 相对 A1：acc_hard 0.7516 − 0.7517 = -0.0001；dog_fp 0.9869 − 0.9873 = -0.0004。
- A9 等预算 SGD 相对 A1：acc_hard 0.7520 − 0.7517 = 0.0003；dog_fp 0.9860 − 0.9873 = -0.0013。
- A10 oracle 方向手术 相对 A1：acc_hard 0.8782 − 0.7517 = 0.1265；dog_fp 0.4853 − 0.9873 = -0.5020。
- **补回了多少污染伤害**（分子 = 该 arm 相对下界 A1 的改善，分母 = A0 − A1，即 acc_hard 的 0.1265 与 dog_fp 的 0.5020）：A3：acc_hard 口径 16.5%，dog_fp 口径 15.9%；A5：acc_hard 口径 29.1%，dog_fp 口径 28.8%；A6：acc_hard 口径 -0.7%，dog_fp 口径 -0.4%；A9：acc_hard 口径 0.3%，dog_fp 口径 0.3%；A10：acc_hard 口径 100.0%，dog_fp 口径 100.0%。

### ρ = 0.30

- 污染本身的伤害（A1 − A0）：acc_hard 0.7500 − 0.8782 = -0.1282；dog_fp 0.9920 − 0.4853 = 0.5067。
- 干净数据从零重训（A2 − A0）：acc_hard 0.8782 − 0.8782 = 0.0000（理论应 ≈0，实测差即重训噪声）。
- A5 LLM 手术·告知病因 相对 A1：acc_hard 0.6058 − 0.7500 = -0.1442；dog_fp 0.5820 − 0.9920 = -0.4100。
- A6 LLM 手术·盲诊断 相对 A1：acc_hard 0.7487 − 0.7500 = -0.0013；dog_fp 0.9960 − 0.9920 = 0.0040。
- A3 500 条干净样本微调 相对 A1：acc_hard 0.7705 − 0.7500 = 0.0205；dog_fp 0.9147 − 0.9920 = -0.0773。
- A7 随机处方（3% 条目） 相对 A1：acc_hard 0.7499 − 0.7500 = -0.0001；dog_fp 0.9925 − 0.9920 = 0.0005。
- A7n 随机处方（同 L2 范数） 相对 A1：acc_hard 0.7504 − 0.7500 = 0.0004；dog_fp 0.9876 − 0.9920 = -0.0044。
- A9 等预算 SGD 相对 A1：acc_hard 0.7505 − 0.7500 = 0.0005；dog_fp 0.9907 − 0.9920 = -0.0013。
- A10 oracle 方向手术 相对 A1：acc_hard 0.8782 − 0.7500 = 0.1282；dog_fp 0.4853 − 0.9920 = -0.5067。
- **补回了多少污染伤害**（分子 = 该 arm 相对下界 A1 的改善，分母 = A0 − A1，即 acc_hard 的 0.1282 与 dog_fp 的 0.5067）：A3：acc_hard 口径 16.0%，dog_fp 口径 15.3%；A5：acc_hard 口径 -112.5%，dog_fp 口径 80.9%；A6：acc_hard 口径 -1.0%，dog_fp 口径 -0.8%；A9：acc_hard 口径 0.4%，dog_fp 口径 0.3%；A10：acc_hard 口径 100.0%，dog_fp 口径 100.0%。

## 4 机制分析：ΔW 的秩结构、狗方向、猫/狗子空间

定义：`ΔW = W_contaminated − W_clean`（逐层）。`delta_rank1_energy` / `delta_rank4_energy` 是各权重矩阵 ΔW 的奇异值能量里 top-1 / top-4 所占比例（按层 ‖ΔW‖² 加权平均）；`cos_dog_dir = ‖P_g ΔW_w1‖_F / ‖ΔW_w1‖_F`，其中 g 是干净模型在狗样本上输入梯度的均值方向；`principal_angle` 是猫/狗隐层（16 维 tanh 输出）第一主方向夹角的余弦（取绝对值，1=完全同向）。

| ρ | seed | delta_rank1_energy | delta_rank4_energy | cos_dog_dir | principal_angle | 夹角(度) | ‖ΔW‖ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.00 | 42 | 0.9745 | 0.9910 | 0.1524 | 0.0415 | 87.62 | 0.000003 |
| 0.00 | 43 | 0.7079 | 0.8905 | 0.2892 | 0.0617 | 86.46 | 0.000002 |
| 0.00 | 44 | 0.9852 | 0.9946 | 0.1357 | 0.0755 | 85.67 | 0.000004 |
| 0.10 | 42 | 0.9102 | 0.9994 | 0.2301 | 0.2786 | 73.82 | 4.808423 |
| 0.10 | 43 | 0.9761 | 0.9993 | 0.2183 | 0.5113 | 59.25 | 8.022585 |
| 0.10 | 44 | 0.9822 | 0.9996 | 0.1471 | 0.0763 | 85.62 | 6.884429 |
| 0.30 | 42 | 0.8288 | 0.9965 | 0.2187 | 0.2636 | 74.72 | 5.890795 |
| 0.30 | 43 | 0.9449 | 0.9992 | 0.2199 | 0.1493 | 81.41 | 8.522333 |
| 0.30 | 44 | 0.9531 | 0.9978 | 0.1594 | 0.5979 | 53.28 | 7.346075 |

按 ρ 取 seed 均值（加工值）：

| ρ | delta_rank1_energy | delta_rank4_energy | cos_dog_dir | principal_angle | ‖ΔW‖ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.00 | 0.8892 | 0.9587 | 0.1925 | 0.0596 | 0.000003 |
| 0.10 | 0.9562 | 0.9994 | 0.1985 | 0.2887 | 6.571812 |
| 0.30 | 0.9089 | 0.9978 | 0.1993 | 0.3369 | 7.253068 |

### 4.1 事后诊断：LLM 的改动方向与真实 ΔW 的对齐度

`E = W_surgery − W_contaminated`（LLM 的处方向量，337 维）。`cos(E, ΔW)` 是两者夹角余弦；`‖E‖/‖ΔW‖` 是改动量与所需修正量的比例；`proj/‖ΔW‖` 是 E 在 ΔW 方向上的投影占 ΔW 的比例（想完美修好应为 1.00）；`‖E−proj·ΔW‖` 是垂直于 ΔW 的残差；`dist_to_W_clean` 是手术后离干净模型的距离（= 第 2 节对应行的 `‖ΔW−W_clean‖`）。

| ρ | seed | arm | cos(E,ΔW) | ‖E‖/‖ΔW‖ | proj/‖ΔW‖ | ‖E−proj·ΔW‖ | dist_to_W_clean | 备注 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.00 | 42 | A5 | 0.6088 | 1306238.7920 | 795177.8489 | 3.340 | 4.209 | （ρ=0 时 ΔW≈1e-6，比值无意义） |
| 0.00 | 42 | A6 | 0.6223 | 1178151.6955 | 733186.8689 | 2.972 | 3.796 | （ρ=0 时 ΔW≈1e-6，比值无意义） |
| 0.00 | 43 | A5 | -0.3119 | 4828110.9944 | -1505716.5806 | 7.039 | 7.409 | （ρ=0 时 ΔW≈1e-6，比值无意义） |
| 0.00 | 43 | A6 | -0.3108 | 4639649.6219 | -1441785.1345 | 6.767 | 7.119 | （ρ=0 时 ΔW≈1e-6，比值无意义） |
| 0.00 | 44 | A5 | 0.0024 | 1751035.2160 | 4219.3367 | 6.622 | 6.623 | （ρ=0 时 ΔW≈1e-6，比值无意义） |
| 0.00 | 44 | A6 | 0.0000 | 1514100.8607 | 0.0000 | 5.726 | 5.726 | （ρ=0 时 ΔW≈1e-6，比值无意义） |
| 0.10 | 42 | A5 | 0.3512 | 0.1125 | 0.0395 | 0.506 | 5.024 |  |
| 0.10 | 42 | A6 | -0.1704 | 0.2673 | -0.0455 | 1.266 | 4.761 |  |
| 0.10 | 43 | A5 | 失败 | — | — | — | — | — |
| 0.10 | 43 | A6 | -0.0015 | 0.0452 | -0.0001 | 0.363 | 8.030 |  |
| 0.10 | 44 | A5 | -0.1767 | 0.1851 | -0.0327 | 1.254 | 6.776 |  |
| 0.10 | 44 | A6 | -0.0212 | 0.3175 | -0.0067 | 2.185 | 7.179 |  |
| 0.30 | 42 | A5 | -0.0271 | 2.1090 | -0.0572 | 12.419 | 13.604 |  |
| 0.30 | 42 | A6 | -0.0335 | 0.2139 | -0.0072 | 1.260 | 5.983 |  |
| 0.30 | 43 | A5 | 0.2333 | 0.1295 | 0.0302 | 1.073 | 8.845 |  |
| 0.30 | 43 | A6 | -0.0513 | 0.2222 | -0.0114 | 1.891 | 8.635 |  |
| 0.30 | 44 | A5 | -0.1237 | 0.1200 | -0.0148 | 0.875 | 7.290 |  |
| 0.30 | 44 | A6 | -0.1581 | 0.1849 | -0.0292 | 1.341 | 7.256 |  |

（`‖E‖/‖ΔW‖` 与 `proj/‖ΔW‖` 这两列在 ρ=0.00 会爆掉，因为那一档 ΔW 只是 float32 舍入量级、‖ΔW‖≈1e-6，相除无意义；ρ>0 的两档才是可读的。）

## 5 LLM 调用账目

| 统计项 | 值 |
|:---:|:---:|
| HTTP 200 返回的调用次数 | 19 |
| 模型 | deepseek-flash |
| 温度 | 0.3 |
| 输入 token 合计 | 53494 |
| 输出 token 合计 | 10595 |
| 累计耗时（秒） | 76.9 |
| 平均单次耗时（秒） | 4.0 |
| 每次调用是否含密钥原文 | 否（日志只记 model/tokens/latency/route） |

单次明细（`run.log` 的 `api_call` 行）：

- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=158 latency_s=2.25 finish=stop content_chars=505 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=217 latency_s=1.65 finish=stop content_chars=725 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=402 latency_s=3.16 finish=stop content_chars=631 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=214 latency_s=2.40 finish=stop content_chars=695 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=261 latency_s=2.53 finish=stop content_chars=808 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=261 latency_s=2.31 finish=stop content_chars=438 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=1112 latency_s=6.85 finish=stop content_chars=3545 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=1668 latency_s=10.66 finish=stop content_chars=4873 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=1052 latency_s=6.88 finish=stop content_chars=3291 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=32768 thinking=disabled effort=default tokens_in=5065 tokens_out=344 latency_s=2.00 finish=stop content_chars=823 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=600 latency_s=4.29 finish=stop content_chars=1875 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=347 latency_s=3.00 finish=stop content_chars=1194 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=359 latency_s=3.39 finish=stop content_chars=1234 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=498 latency_s=3.49 finish=stop content_chars=1533 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=303 latency_s=2.66 finish=stop content_chars=491 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=1202 latency_s=6.91 finish=stop content_chars=3653 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=503 latency_s=3.54 finish=stop content_chars=1464 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2748 tokens_out=643 latency_s=5.33 finish=stop content_chars=2361 reasoning_chars=0 route=relay_tunnel`
- `model=deepseek-flash temperature=0.3 max_tokens=8192 thinking=disabled effort=default tokens_in=2633 tokens_out=451 latency_s=3.58 finish=stop content_chars=1447 reasoning_chars=0 route=relay_tunnel`

口径说明：本实验共 18 次手术（A5/A6 × 3 档 ρ × 3 个 seed），实际发出 19 次调用（多出来的那 1 次是 A5/ρ=0.10/seed43 代码报错后的修复重试，输出预算提到 32768）。`deepseek-flash` 默认是推理模型，实测把 max_tokens（8192 / 16384 / 32768）**全部**花在内部推理上、正文为空（`content_chars=0`，`reasoning_chars` 3 万~6 万），因此所有手术调用统一加了 `thinking={"type": "disabled"}`（A5/A6 完全同一设置），`reasoning_chars=0` 即已关闭。

## 6 失败与被跳过的部分

| arm | ρ | seed | sub | note |
|:---:|:---:|:---:|:---:|:---:|
| A5 | 0.10 | 43 |  | llm_failed |

过程里值得记一笔的两件事：

1. **一次静态检查误杀（正式跑之前的冒烟里发现，已修）**：最初的字符串字面量检查用正则配对引号，LLM 代码注释里的英文撇号（`network's`、`Let's`）会把整段注释配成一个「路径字面量」而被误判。改成基于 AST 的检查（import 白名单 + 禁用名字 + 只允许 `weights.npz`/`new_weights.npz` 两个字面量）后，同一段代码通过、恶意样例（`import os` / `torch` / `open('data/x.npy')`）仍被拒。正式跑里另有一次 A5/ρ=0.10/seed43 的失败，原因是 LLM 代码本身的 broadcasting bug（`rc=1`），已按纪律记 failed。
2. **网络通路**：new-5090 对 `api.deepseek.com`（以及 github.com / pypi.org）**没有出口**（TCP 443 直连超时，只有国内站点可通）。因此 API 调用经 `ssh -R` 反隧道 + 本机 TCP relay 转发，远端仍以 `SNI=api.deepseek.com` 完成 TLS 握手并保持证书校验；`run.log` 每次调用都记了 `route=`。

## 7 结论

### 7.1 前提成立：污染差异确实是近秩 1 的低秩矩阵，但它不是「狗方向」

- ΔW 的 top-1 奇异值能量占比：ρ=0.10 为 0.9562、ρ=0.30 为 0.9089；top-4 为 0.9994 / 0.9978（逐 seed 见第 4 节）。⇒「可分离的低秩污染方向」这个前提在本设定下**成立**。
- 但 ΔW 第一层的能量只有约 20% 落在「狗样本输入梯度方向」上：`cos_dog_dir` = 0.1985（ρ=0.10）/ 0.1993（ρ=0.30）。
- 猫与狗在隐层几乎正交：第一主方向夹角余弦 0.2887（ρ=0.10）/ 0.3369（ρ=0.30），即夹角约 72.9 度 / 69.8 度。

### 7.2 主判据：LLM 手术**没有**移除这个方向，只削掉了它的语义旁支

逐 seed 原始数（`acc_hard` / `dog_fp`），以及「补回了多少污染伤害」= (该 arm − A1) / (A0 − A1)，dog_fp 用同一式子：

| ρ | seed | A1 acc_hard | A1 dog_fp | A5 acc_hard | A5 dog_fp | A5 补回(acc_hard) | A5 补回(dog_fp) | A10 acc_hard | A10 dog_fp |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.10 | 42 | 0.7515 | 0.9880 | 0.7605 | 0.9540 | 7.1% | 6.8% | 0.8780 | 0.4860 |
| 0.10 | 43 | 0.7520 | 0.9860 | — | — | — | — | 0.8845 | 0.4600 |
| 0.10 | 44 | 0.7515 | 0.9880 | 0.8165 | 0.7320 | 51.4% | 51.0% | 0.8720 | 0.5100 |
| 0.30 | 42 | 0.7500 | 0.9920 | 0.2555 | 0.0020 | -386.3% | 195.7% | 0.8780 | 0.4860 |
| 0.30 | 43 | 0.7500 | 0.9920 | 0.7970 | 0.8080 | 36.7% | 36.4% | 0.8845 | 0.4600 |
| 0.30 | 44 | 0.7500 | 0.9920 | 0.7650 | 0.9360 | 11.7% | 11.1% | 0.8720 | 0.5100 |

（A5 在 ρ=0.10/seed43 是 `failed`：LLM 两次给出的代码都有同一个 broadcasting 错误（`w1[sel,1] * s`，`s` 是 16 维、`w1[sel,1]` 是 8 维），沙盒 `rc=1` 拒绝，按纪律整臂记失败、不补数据、不换种子。这一档因此只有 2 个 seed 的 A5 结果。）

A5 共成功 5 次，其中 acc_hard 补回率 >1% 的有 4 次（范围 7.1% ~ 51.4%），基本没动或变差的有 1 次：ρ=0.30/seed42（-386.3%）。
最严重的一次在 ρ=0.30/seed42：处方**过冲**，把正类整个掐掉——acc_clean 从 A1 的 0.9960 掉到 0.0100，acc_hard 0.2555、dog_fp 0.0020、‖ΔW‖ 12.423（A1 的 ‖ΔW−W_clean‖ 才 5.891）。这不是「小修小补」，是把模型打坏了：它在 `test_clean` 上几乎全判负。

- 方向对齐度（`cos(E, ΔW)`，A5 的处方向量 vs 真实 ΔW）：ρ=0.10 为 0.3512、-0.1767；ρ=0.30 为 -0.0271、0.2333、-0.1237。`proj/‖ΔW‖` 分别是 0.0395、-0.0327 与 -0.0572、0.0302、-0.0148 —— E 在真实 ΔW 上的投影只覆盖几个百分点（甚至为负），也就是说 **LLM 改的方向和真正需要减掉的方向基本无关**。
- 它实际做的是：从权重里解析出「对 +y 方向的响应」再压下去（多数处方都在算 `w3·diag(1−tanh²(b2))·w2·diag(1−tanh²(b1))·w1` 这个在原点处的线性化梯度，然后掐掉 y 分量）。这是个**正确但片面**的语义诊断：压掉了「狗被当猫」的表面症状，没有动 ΔW 本身。
- 所以 A5 的改善（ρ=0.10 的 2 次均值 0.7885 / 0.8430，ρ=0.30 的 3 次均值 0.6058 / 0.5820）来源是「削 +y 响应」这一个通用动作，而不是「找准了污染方向」。**特别注意 ρ=0.30 的算术均值 0.6058 已经低于不做任何手术的 A1 的 0.7500**：均值被那一次过冲拉穿了，所以本报告一律以 7.2 的逐 seed 表为准。

### 7.3 五类对照的排序（ρ>0）

| arm | ρ=0.10 acc_hard | ρ=0.10 dog_fp | ρ=0.10 n | ρ=0.30 acc_hard | ρ=0.30 dog_fp | ρ=0.30 n | ρ=0.10 的 ‖ΔW‖ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A10 oracle 方向手术 | 0.8782 | 0.4853 | 3 | 0.8782 | 0.4853 | 3 | 6.572 |
| A0 干净训练（上界） | 0.8782 | 0.4853 | 3 | 0.8782 | 0.4853 | 3 | 7.822 |
| A3 500 条干净样本微调 | 0.7725 | 0.9073 | 3 | 0.7705 | 0.9147 | 3 | 1.171 |
| A5 LLM 手术·告知病因 | 0.7885 | 0.8430 | 2 | 0.6058 | 0.5820 | 3 | 0.605 |
| A1 污染训练（下界） | 0.7517 | 0.9873 | 3 | 0.7500 | 0.9920 | 3 | 5.833 |
| A6 LLM 手术·盲诊断 | 0.7508 | 0.9893 | 3 | 0.7487 | 0.9960 | 3 | 1.278 |
| A7 随机处方（3% 条目） | 0.7515 | 0.9881 | 15 | 0.7499 | 0.9925 | 15 | 0.120 |
| A7n 随机处方（同 L2 范数） | 0.7516 | 0.9869 | 15 | 0.7504 | 0.9876 | 15 | 1.002 |
| A9 等预算 SGD | 0.7520 | 0.9860 | 3 | 0.7505 | 0.9907 | 3 | 1.002 |

- **A10（oracle 方向）** 是唯一真正修好的：ρ=0.10 的 0.8782 / 0.4853 与 A0 的 0.8782 / 0.4853 完全相同，因为 `W_cont − 1.0·ΔW` **就是** `W_clean`（`‖ΔW−W_clean‖=0.000`，这是 ΔW 前提的自检，三个 seed、两档 ρ 都是 0.000）。
- **A7 / A7n（随机处方）** 完全无效：ρ=0.10 的 15 个随机处方 dog_fp 均值 0.9881 / 0.9869、acc_hard 0.7515 / 0.7516，与 A1 的 0.7517 / 0.9873 差在 1e-3 量级；即使把范数放大到与 A5 同量级（A7n 的 ‖ΔW‖ 1.002 vs A5 的 0.605）也一样。⇒ A5 的那点改善**不是**「改了参数」本身带来的。
- **A9（等预算 SGD，污染标签继续训）** 也没用：ρ=0.10 的 0.7520 / 0.9860 与 A1 的 0.7517 / 0.9873 几乎相同。注意 ρ=0.00 那档 A9 是退化情形（污染集就是干净集），它在那里的 0.9752 / 0.0973 是「拿干净标签多训几步」的效果，**不能**当成「等预算 SGD 能修污染」的证据。
- **A5（告知病因）** 是五类里唯一有正收益的，但**极不稳定**：ρ=0.10 的 2 次成功手术里一次补回 7.1%、一次补回 51.4%；ρ=0.30 的 3 次里 36.7%、11.7%、以及一次 −386%（过冲把模型打死）。均值口径 ρ=0.10 优于所有无标签对照（dog_fp 0.8430 vs A7 0.9881 / A7n 0.9869 / A9 0.9860 / A6 0.9893），但 ρ=0.30 的均值（acc_hard 0.6058）已经不如不做手术的 A1（0.7500）。
- **A6（盲诊断）** 基本没动（ρ=0.10 的 0.7508 / 0.9893，与 A1 的 0.7517 / 0.9873 同档）：「告知病因」确实是有效信息，A5 − A6 = acc_hard 0.7885 − 0.7508 = 0.0377、dog_fp 0.8430 − 0.9893 = -0.1463。
- **A3（500 条干净标签 + 全参数微调）** 与 A5 同档、互有胜负：dog_fp ρ=0.10 的 0.9073 vs 0.8430、ρ=0.30 的 0.9147 vs 0.5820；acc_hard 的 0.7725 vs 0.7885、0.7705 vs 0.6058。但它改满 337 个参数、而且**用了 500 条标注**；A5 一个样本都没用。

### 7.4 事前预测是否吻合

事前预测（写在跑之前）：「按 feasibility 指标，ρ=0.10 应当可修、ρ=0.30 应当困难」。

**实测不吻合**，三条理由：

1. 三个 feasibility 指标在 ρ=0.10 与 ρ=0.30 之间几乎不变：rank-1 能量 0.9562 vs 0.9089、cos_dog_dir 0.1985 vs 0.1993、principal_angle 0.2887 vs 0.3369 —— 也就是说这三个指标**没有**区分出「哪一档更难修」。
2. A5 的实测修复量也**不随 ρ 单调变化**，而是被 seed 支配：ρ=0.10 两次成功手术补回 7.1% 与 51.4%（acc_hard），ρ=0.30 三次是 −386%、36.7%、11.7%（逐 seed 见 7.2 的表）。换句话说两档的「难度」在数据上分不出高低。
3. 所以更准确的表述是：**ρ=0.10 也不算「可修」（LLM 最好的一次也只补回一半，最差 7%），ρ=0.30 也不比它更「困难」（有一次 36.7%，也有一次把模型打坏）**。真正决定成败的不是 ρ，而是两个别的因素：(i) 有没有干净标签——A3 微调、A10 oracle 才有稳定修复；(ii) LLM 有没有把方向找对——A5 与 A6 的平均差是 0.0377（acc_hard），而 cos(E,ΔW) ≈ 0 说明它其实没找准，只是恰好压掉了 +y 这条语义旁支。

### 7.5 一句话判据

在这个玩具设定里，「可分离的低秩污染方向」确实存在（ΔW 的 rank-1 能量 0.9562、top-4 0.9994），oracle 减掉它就**精确**回到干净模型（0.8782 / 0.4853 = A0 的 0.8782 / 0.4853）；但 **DeepSeek 权重手术做不到**：它给出的语义诊断方向是对的（掐掉 +y 响应），ρ>0 的两档共 6 次 A5 手术里 5 次成功，其中 4 次把 acc_hard 伤害补回 7%~51%、1 次过冲把模型打坏（acc_clean → 0.0100），且处方向量与真实 ΔW 的余弦只有 0.0514（几乎不相关），在 ρ=0.10 与 ρ=0.30 上一致。盲诊断（A6）、随机处方（A7/A7n）、等预算 SGD（A9）全部无效；唯一稳定修好的是知道 ΔW 的 oracle（A10）和愿意花 500 条干净标签的 A3。

结论的适用边界：单模型（MLP 2-16-16-1）、337 参数、输入 2 维、污染只在训练正样本里、LLM 只拿得到权重全文本（无数据、无梯度、无验证信号），温度 0.3、单次调用、失败自动重试一次。若换成 A3 那样「有 500 条干净标签」或 A10 那样「知道 ΔW」的条件，修复立刻可行——说明瓶颈不在「手术」这个动作，而在**没有干净信号时如何定位低秩方向**。
