# EDA 结论（MATR SOH）

- 数据：180 电芯，154,231 个循环；`model_eligible` 154,140 条。
- CV 窗口有效率：99.42%；b2 批次最低（96.42%）。
- 冻结 10 维：CCCT, CVCT, TCT, CVCT_ratio, t50, I50, auc_y, beta, dT_CV, dTdt_max；train 覆盖率均为 100%。
- 剔除：FST（覆盖 60.7%）、I350_ratio（88.9%）；tau_CV/t10/dVdt_345_360/dV_10s/T_max（跨 batch 符号一致率 50%）；T_mean（|rho|=0.22，b2/b4 近 0）。
- 冗余：tau_CV~t10 |rho|=0.97、T_mean~T_max 0.955；两者均未进入最终 10 维。
- Split：{'train': 105, 'val': 39, 'test': 36}；测试集末期 SOH 45.07%–87.37%。
- 风险：低 SOH（<60%）样本少，RF 外推弱；CCCT 是强特征但协议敏感；标签有 15–45% 正 ΔSOH，PINN 如后续使用必须软单调。

## 泄漏审计
- 10 个 HI 全部来自充电 V/I/T/时间；不使用同循环放电容量、Qdlin/Vdlin、SOH 或未来循环。
- 标准化/中位数/特征选择只用 train；test 只在最终评估使用一次。