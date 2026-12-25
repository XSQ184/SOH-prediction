# 训练配置记录（PPT 第 83 页）

- 生成时间：2026-12-11T07:31:51
- git commit：`13fe16fa589dc2b620c22b87719c9f27975d7839`
- 特征：CCCT, CVCT, TCT, CVCT_ratio, t50, I50, auc_y, beta, dT_CV, dTdt_max
- train/val：90421 / 33231 行；105 / 39 电芯

| PPT 83 配置项 | Ridge | Random Forest |
|---|---|---|
| Random seed | deterministic | [42, 43, 44] |
| Optimizer | N/A（闭式解） | N/A（无梯度训练） |
| Learning rate | N/A | N/A |
| Batch size | N/A（全量 train） | N/A（bootstrap） |
| Epochs | N/A | N/A |
| Scheduler | N/A | N/A |
| Early stopping | N/A；val MAE 选 alpha | N/A；val MAE 选网格 |
| Dropout | N/A | N/A |
| Checkpoint selection | alpha=1e-05 | {'max_depth': None, 'min_samples_leaf': 5, 'max_features': 1.0} + 3 seeds 平均 |
| 损失函数 | MSE + alpha·L2 | MSE criterion |

## 补充记录
- Ridge alpha 网格：['1e-5', '1e-4', '1e-3', '1e-2', '1e-1', 1, 10, 100]
- RF 搜索空间：max_depth=[None, 10], min_samples_leaf=[1, 5], max_features=[1.0]
- 样本过滤：`cv_window_ok & model_eligible & label_valid`
- split：battery-level，train/val/test = 105/39/36 电芯；test 只评一次
- 环境：Python 3.12.16, numpy 1.26.4, pandas 3.0.6, sklearn 1.9.1