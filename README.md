# SOH-PINN — MATR 未见电芯的逐循环 SOH 估计

> 任务：仅用充电 V/I/T/时间，估计训练阶段未见电芯的当前循环 SOH。  
> 本 README 按 PPT 第 81–87 页实验步骤组织；PPT 第 87 页交付物对照见下表。

## 交付物清单（PPT 第 87 页对照）

本仓库（即本压缩包解压后的 `SOH/` 目录）按 PPT 第 87 页“最终交付物”组织；科研报告与答辩 PPT 单独提交，**不在本压缩包内**。

| 第 87 页交付物 | 包内位置 | 说明 |
|---|---|---|
| 独立代码仓库及 README | `SOH/`、`README.md` | 源码 `src/`、配置 `configs/`、脚本 `scripts/` |
| 环境配置与运行命令 | `requirements.txt`、§8.1 一键/分步命令、`scripts/run_all.ps1` | conda env `batteryml`，Python 3.12（见 §8） |
| `soh_labels.csv` | `outputs/soh_labels.csv`（另保留 `outputs/soh_labels.csv.gz`） | 180 电芯 / 154,231 行；SHA256 见 `outputs/manifest.json` |
| 固定 `split.json` | `outputs/split.json`、`outputs/split.sha256` | battery_id 级 train/val/test = 105/39/36，哈希冻结 |
| EDA Notebook | `notebooks/01_eda.ipynb` | 已执行，0 error |
| 模型配置及随机种子 | `configs/*.yaml`、`outputs/baseline/run_config.json`、`outputs/pinn_a_cloud/pinn_a_fix/run_*.json`、`outputs/route_b_cloud/run_*.json`、`outputs/forecast_100_30/run_config_100_30.json` | seeds 42/43/44；每个主表行有对应配置 |
| `predictions.csv` | `outputs/predictions.csv` | test 逐循环预测（Ridge / RF，29,602 行） |
| `metrics.csv` | `outputs/metrics.csv`、`outputs/metrics_per_cell.csv`、`outputs/metrics_by_soh_bin.csv`、`outputs/metrics_by_batch.csv` | 总体 / 逐电芯 / 分 SOH 区间 / 分 batch |
| 完整实验结果表 | `outputs/baseline/feature_ablation_val.csv`、`outputs/pinn_analysis/*.csv`、`outputs/forecast_100_30/*.csv`、`outputs/logs/failure_analysis.md` | Baseline、特征消融、路线 B / PINN 对照与结构消融、100→30、失败分析 |
| 6–8 页科研报告 | 单独提交（不随本包） | — |
| 6–8 页答辩 PPT | 单独提交（不随本包） | — |

> 压缩包未包含：`reports/`（报告与 PPT）、`outputs/figures/`（分析图表）、`.venv/`、`.git/`、`outputs/archive/`、`outputs/cv_sequences/`（路线 B 序列中间件，约 35 MB，可用 `src/features/cv_sequence_extract.py` 从原始 MATR 重新生成）、`pinn_a_upload.tar.gz`、`__pycache__/`。
> 解压后在仓库根目录运行 `python scripts/check_deliverables.py` 可复核交付物（20/20 PASS）。

## 0. 任务与边界（PPT 第 6/55/69/86 页）

| 项 | 冻结选择 |
|---|---|
| 任务 | 设定 B：未见电芯的 cycle-level SOH 估计（**不是** 100→30 未来预测） |
| 标签 | `SOH_k = Q_dis,k / Q_nom`，`Q_nom = 1.1 Ah` |
| 主输入 | 最后一个充电循环的 **3.60 V CV 段** + 3.45–3.60 V 电压窗的 V/I/T/时间 |
| 禁止 | 同循环放电容量、`Qdlin`/`Vdlin`、充放电容量及派生量、完整放电时长、SOH、未来循环 |
| 划分 | 先按 `battery_id` 固定 train/val/test；`test` 不参与特征选择、标准化、调参 |
| 评价 | MAE / RMSE / R²（百分点）+ 逐电芯 macro + 分 SOH 区间 |
| test 纪律 | 特征/超参冻结后只评一次 |

## 1. 实验流程总览（PPT 第 81–87 页）

| 步骤 | 内容 | 产物 |
|---|---|---|
| 1 数据与标签（82） | 标签、质检、battery-level split | `soh_labels.csv`、`split.json` |
| 2 窗口与 HI（29–37） | 3.60 V CV 窗口；19 候选 → 10 维 | `outputs/features.csv`、`configs/features.yaml` |
| 3 公共 Baseline（85） | Ridge / Random Forest | `outputs/baseline/metrics_val.csv` |
| 4 自主算法（86） | CV 弛豫特征 A1；对比 + 特征消融 | `outputs/baseline/feature_ablation_val.csv` |
| 5 评价与 test（84/85） | MAE/RMSE/R²、分区间/分 batch | `outputs/metrics*.csv` |
| 6 失败分析（87） | 4 个案例 + 协议切换子群 | `outputs/logs/failure_analysis.md` |
| 7 复现与交付（83/87） | 一键脚本、配置、检查、commit | `scripts/run_all.ps1`、`scripts/check_deliverables.py` |
| 8 100→30 补充（71–80） | 双时序因果预测（补充实验） | `outputs/forecast_100_30/`（§9） |
| 9 路线 B（86） | PINN-A / PINN / CNN 深度模型 + 结构消融 | `outputs/pinn_analysis/`、`outputs/route_b_cloud/`（§10） |

---

## 2. Step 1：数据、标签与 split（PPT 第 82 页）

**数据**：`D:\Research\BatteryML\data\processed\MATR`，180 个 LFP/石墨电芯，1.1 Ah，2.0–3.6 V。  
**关键单位**：`time_in_s` 实际是**分钟**，时间特征统一 `×60`。

### 2.1 标签与质检

```text
Q_dis,k = max(discharge_capacity_in_Ah) 在第 k 轮
SOH_k   = Q_dis,k / 1.1 Ah
```

| 指标 | 数值 |
|---|---:|
| 电芯 / 行数 | 180 / 154,231 |
| `label_valid=1` | 154,227 |
| `model_eligible=1` | 154,140 |
| 有效 SOH 范围 | 22.82% – 99.98% |
| 时间毛刺（标签仍有效） | 574 |
| 时长异常（RPT/诊断） | 90 |

- 无效标签 4 条：均为 `Qd>1.15 Ah` 的诊断循环（b1c0 c11、b1c18 c39、b2c12 c252、b2c44 c247）。
- b4c4/b4c31 真实退化到 23–27% SOH；下界用 0.10 Ah，防止误删末期数据。
- b1c0 本脚本 1849/1850，PPT 为 1846/1850；差异来自课程自定义规则/CV 窗口，最终用 `label_valid & model_eligible & cv_window_ok` 联合筛选，不强行凑数。

详细规则与逐电芯统计：`D:\Research\batteryml_soh\README.md`、`outputs/logs/label_qc.json`、`outputs/logs/hi_extract_summary.json`。

### 2.2 电芯级 split

| split | 电芯数 | 占比 |
|---|---:|---:|
| train | 105 | 58.3% |
| val | 39 | 21.7% |
| test | 36 | 20.0% |

- 分层：`batch × end_soh_bin × cycle_bin`，seed=42。
- 三个集合无交集、并集 180；test 覆盖 b1–b4，末期 SOH 45.07%–87.37%。
- `split.json` SHA256：`bd59ae3c…fc0615`；标签 SHA256：`ac1ebe93…2584d`。
- 产物：`outputs/split.json`、`outputs/soh_labels.csv.gz`、`outputs/manifest.json`。

---

## 3. Step 2：窗口与 10 维 HI（PPT 第 29–37 页）

### 3.1 主窗口

- **W_CV**：最后一轮充电中，首次 `V≥3.599 V` 到充电结束（`I≈0.05 A`）；要求 ≥10 采样点、≥20 s、`I0≥0.05 A`。
- 时间戳毛刺在窗口提取前剔除，不直接 `diff(time)`。
- 低 SOH 末期（b4c4/b4c31）`I0` 会降到约 0.14 A；阈值放到 0.05 A，避免整段丢失。

### 3.2 19 个候选 → 10 维

筛选只用 train（105 电芯）；规则：覆盖率 ≥90%、|Spearman|≥0.3、跨 batch 符号一致率 ≥75%、冗余 |rho|≤0.95。

| 类别 | 最终 10 维 | 物理含义 |
|---|---|---|
| 时间 | `CCCT` | 最终恒流段时长 |
| 时间 | `CVCT` | 3.60 V 恒压段时长 |
| 时间 | `TCT` | 最终充电总时长 |
| 时间 | `CVCT_ratio` | `CVCT/TCT` |
| 时间 | `t50` | CV 电流降到 `0.5 I0` 的时间 |
| CV 衰减 | `I50` | CV 中点归一化电流 |
| CV 衰减 | `auc_y` | `∫(I/I0)du` |
| CV 衰减 | `beta` | 拉伸指数弛豫斜率 |
| 温度 | `dT_CV` | CV 段温升 |
| 温度 | `dTdt_max` | CV 段最大温升速率 |

**剔除**：`FST`（覆盖 60.7%）、`I350_ratio`（88.9%）；`tau_CV/t10/dVdt_345_360/dV_10s/T_max`（跨 batch 符号一致率仅 50%）；`T_mean`（|rho|=0.22，b2/b4 近 0）；`dI0`（|rho|=0.01）。

- 10 维在 train/val/test 的联合覆盖率均为 **100%**。
- 完整筛选记录：`outputs/logs/feature_screen_train.json`；冻结配置：`configs/features.yaml`。
- EDA：`notebooks/01_eda.ipynb`。

---

## 4. Step 3：公共 Baseline（PPT 第 85 页）

- 模型：**Ridge Regression**（线性）、**Random Forest**（非线性）。
- 输入：A1 10 维；同一 split、同样本过滤（`cv_window_ok & model_eligible & label_valid`）。
- 预处理：中位数/标准化只在 train 拟合；Ridge alpha、RF 网格只在 val 选。
- RF：300 树、`max_depth=None`、`min_samples_leaf=5`、`max_features=1.0`、3 seeds（42/43/44）。
- 不评 test 时只输出 val；test 见 Step 5。

| 模型 | val MAE (pp) | val RMSE (pp) | val R² |
|---|---:|---:|---:|
| Ridge | 1.5812 | 3.3686 | 0.7752 |
| RF ensemble | **0.3410** | **1.6257** | **0.9476** |

配置记录（PPT 第 83 页）：`configs/training_protocol.yaml`、`outputs/baseline/run_config.json`、`outputs/baseline/training_config.md`。

---

## 5. Step 4：自主算法设计与特征消融（PPT 第 86 页）

### 5.1 路线 A：CV 弛豫特征

- **B0（公共 Baseline 面板）**：`CCCT, CVCT, TCT, dT_CV`
- **A1（自主面板）**：B0 + `CVCT_ratio, t50, I50, auc_y, beta, dTdt_max`
- 自主算法 = **A1 10 维 + Random Forest**；Ridge 作为线性对照。
- 新特征：`CVCT_ratio, t50, auc_y, beta, dTdt_max`（`I50` 来自 PPT 候选，但在 A1 中与 CV 衰减组一起使用）。

### 5.2 B0 → A1 对比

| 面板 | 模型 | MAE (pp) | RMSE (pp) | R² |
|---|---|---:|---:|---:|
| B0 core 4 | Ridge | 1.9494 | 3.8186 | 0.7111 |
| B0 core 4 | RF（100 树） | 0.5443 | 2.8226 | 0.8421 |
| A1 full 10 | Ridge | **1.5812** | 3.3686 | 0.7752 |
| A1 full 10 | RF（100 树，消融口径） | **0.3433** | 1.6372 | 0.9469 |
| A1 full 10 | RF（300 树，3 seeds） | **0.3410** | **1.6257** | **0.9476** |

- Ridge MAE 降低 **18.9%**；RF MAE 降低约 **37%**。
- 增量：core 4 → +CV 衰减 4（1.6036 / 0.3498）→ +新增 2（1.5812 / 0.3433）。
- 主要增益来自 **CV 衰减特征**（`t50/I50/auc_y/beta`），`CVCT_ratio/dTdt_max` 边际贡献小。

### 5.3 特征消融

完整合并表：`outputs/baseline/feature_ablation_val.csv`（Ridge 与 RF 同表，RF 为 100 树/1 seed 的同口径消融）。

关键结论：

- **Ridge**：去掉 `CCCT` +0.308、`beta` +0.229、`auc_y` +0.183、`I50` +0.127、`t50` +0.072；`dT_CV/dTdt_max` 略有害（-0.012/-0.005）。
- **RF**：去掉 `CCCT` +0.082、`beta` +0.037、`CVCT_ratio` +0.012、`I50` +0.011、`auc_y` +0.009；去掉 `CVCT` 反而 -0.027，温度类整体 -0.017。
- **类别移除**：时间类去掉后 Ridge/RF MAE 3.819/2.021；CV 衰减类 1.862/0.493；温度类 1.560/0.327。

**顺序说明**：19→10 是 train-only **特征筛选**，不是课程要求的消融；A1 在 `configs/features.yaml` 冻结后才跑后置消融。不根据 val 消融回头修改 A1；负结果如实记录。

---

## 6. Step 5：评价、test 与泛化（PPT 第 84/85 页）

### 6.1 test 一次评估

| 模型 | MAE (pp) | RMSE (pp) | R² | MAE_macro | worst-cell MAE |
|---|---:|---:|---:|---:|---:|
| Ridge | 1.9175 | 3.6620 | 0.6157 | 2.1941 | 11.4439 |
| RF ensemble | **0.3389** | **1.2886** | **0.9524** | **0.3900** | 2.2651 |

RF 三个 seed 的 test MAE：0.3381 / 0.3415 / 0.3379。

### 6.2 分 batch 与分 SOH 区间

| batch | RF MAE | RF RMSE | Ridge MAE |
|---|---:|---:|---:|
| b1 | 0.299 | 1.296 | 1.697 |
| b2 | 0.465 | 1.250 | 3.771 |
| b3 | 0.102 | 0.173 | 1.351 |
| b4 | 0.647 | 2.004 | 1.815 |

| SOH 区间 | n | RF MAE | RF bias | RF RMSE |
|---|---:|---:|---:|---:|
| <60% | 113 | 5.576 | +0.831 | 7.858 |
| 60–75% | 395 | 3.891 | -0.888 | 5.962 |
| 75–80% | 302 | 3.230 | -2.255 | 4.533 |
| 80–85% | 1901 | 0.272 | +0.078 | 0.672 |
| 85–90% | 2886 | 0.233 | +0.101 | 0.614 |
| 90–95% | 8841 | 0.237 | +0.036 | 0.534 |
| 95–100% | 15164 | 0.238 | -0.125 | 1.073 |

结论：**≥80% SOH 很稳（MAE≈0.2–0.3 pp）；<80% 明显变差，<60% 是主要短板。**

### 6.3 外部对照

- BatteryML MATR SOH（Table 4）：RF RMSE 0.53±0.30、LightGBM 0.97、LSTM 1.33、MLP 2.89；我们的 test RMSE 1.29，高于其 RF、低于其 MLP；其特征/划分未明确，不能直接横比。
- BatteryBench MATR batch-4 L2：最佳 point RMSE 8.13 pp；我们的 b4 test RMSE 2.00 pp，但训练时见过其他 b4 电芯，不是公平的 batch-4 留出。
- 结论：没有“好得离谱”的异常；总 MAE 低是因为高 SOH 循环占多数，报告必须同时给 RMSE 和分区间。

---

## 7. Step 6：失败分析（PPT 第 87 页）

完整报告：`outputs/logs/failure_analysis.md`。

| 电芯 | 现象 | 关键证据 |
|---|---|---|
| `MATR_b1c44` | 高 SOH + 高电流 CV | MAE 2.265；cycle 417: SOH 95.0 → pred 63.2，I0=8.00 A、CCCT=130.7 s、t50=463 s |
| `MATR_b4c0` | 低 SOH 拐点 + CCCT=0 | MAE 1.040；<60% MAE 10.00、bias -9.91；cycle 961: SOH 60.5 → 41.3 |
| `MATR_b4c14` | 75–80% 拐点 + CCCT≈6 s | MAE 0.763；75–80% MAE 7.29、bias -7.29；cycle 607: SOH 80.0 → 69.3 |
| `MATR_b2c25` | 高 SOH + CCCT≈10 s（CV-only） | MAE 1.357；CCCT 在 b2 训练分布第 0 百分位、CVCT_ratio 第 95.8 百分位 |

| 子群 | 占比 | MAE (pp) | bias (pp) |
|---|---:|---:|---:|
| I0 ≤ 2 A | 97.54% | 0.241 | -0.034 |
| I0 > 2 A | 2.46% | 4.224 | -1.503 |
| CCCT ≥ 20 s | 92.37% | 0.166 | +0.007 |
| CCCT < 20 s | 7.63% | 2.436 | -1.009 |
| CVCT_ratio ≤ 0.9 | 91.67% | 0.186 | +0.003 |
| CVCT_ratio > 0.9 | 8.33% | 2.018 | -0.873 |
| SOH < 60% | 0.38% | 5.576 | +0.831 |

**首要失败模式是协议切换**：`I0>2 A`、`CCCT<20 s`、`CVCT_ratio>0.9` 三个子群重叠，只占 2.5–8%，MAE 却是主 regime 的约 10 倍；现有 `model_eligible` 抓不到协议切换。改进方向：加入 `I0`/协议标志、协议族分层、低 SOH 重采样、拐点分段模型。

---

## 8. Step 7：可复现与交付物（PPT 第 83/87 页）

### 8.1 一键复现

```powershell
# 完整流程（约 15–20 分钟；会评估一次 test）
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

单独命令：

环境准备（只需一次）：

```powershell
conda create -n batteryml python=3.12 -y
conda activate batteryml
pip install -r requirements.txt
# 路线 B / PINN-A 另需 PyTorch（GPU 版按平台选择 CUDA index-url：https://pytorch.org/get-started/locally/）
```

分步命令（在仓库根目录执行；`scripts\run_all.ps1` 默认使用 `D:\anaconda3\envs\batteryml\python.exe`，可用 `-Python` 指定其他解释器）：

```powershell
$PY = "D:\anaconda3\envs\batteryml\python.exe"
& $PY src\features\hi_extract.py --workers 4 --out outputs\features.csv
& $PY src\models\baseline.py --fixed-rf --n-estimators 300 --seeds 42,43,44 --ablation
& $PY src\models\final_eval.py --eval-test --n-estimators 300
& $PY src\models\ablation_export.py
& $PY src\models\consolidate_results.py
& $PY scripts\check_deliverables.py
```

### 8.2 交付物清单

| 交付物 | 位置 |
|---|---|
| 代码仓库 + README | 本压缩包解压后的 `SOH/` 目录、`README.md`（原仓库 `D:\SOH`，main） |
| 环境 | `requirements.txt`；conda env `batteryml`（Python 3.12） |
| `soh_labels.csv` | `outputs/soh_labels.csv` + `outputs/soh_labels.csv.gz`（原始副本 `D:\Research\batteryml_soh\soh_labels.csv`） |
| 固定 `split.json` | `outputs/split.json`、`outputs/split.sha256` |
| EDA Notebook | `notebooks/01_eda.ipynb`（已执行） |
| 模型配置/种子 | `configs/*.yaml`、`outputs/baseline/run_config.json`、`outputs/pinn_a_cloud/pinn_a_fix/run_*.json`、`outputs/route_b_cloud/run_*.json`、`outputs/forecast_100_30/run_config_100_30.json` |
| `predictions.csv` / `metrics.csv` | `outputs/`（含 `metrics_per_cell.csv`、`metrics_by_soh_bin.csv`、`metrics_by_batch.csv`） |
| 完整结果表 | `outputs/baseline/feature_ablation_val.csv`、`outputs/pinn_analysis/*.csv`、`outputs/forecast_100_30/*.csv`、`outputs/logs/failure_analysis.md` |
| 6–8 页报告 / 答辩 PPT | 单独提交，不随本压缩包（源文件在 `reports/`，未打包） |

### 8.3 检查

```powershell
# 在仓库根目录执行；脚本按自身位置定位仓库，验证包内 soh_labels.csv / features.csv 等
& $PY scripts\check_deliverables.py
# 当前 20/20 PASS
```

---

## 9. Step 8：100→30 双时序因果预测（补充实验，PPT 第 71–80 页）

**定位**：历史预测案例，不是课程必做的 cycle-level 任务；单独报告，不与 §6 主表混比。

- 沿用冻结的 battery-level split，在每个 split 内部重新生成窗口；窗口不跨电芯、不跨 split。
- 输入：过去 100 个循环的（a）10 维 HI 序列（慢时间）+（b）每个循环 3.60 V CV 段 `I/I0` 序列（快时间，64 点 + mask）。
- 标签：未来 30 个循环 SOH。
- 模型：CV 1D-CNN（快分支）+ HI MLP（慢分支）→ **attention-gated fusion** → **5 层因果 TCN**（d=1,2,4,8,16，感受野 125）→ **4 头 cycle attention** → 学习式 anchor + 30 步增量。
- Baseline：persistence、Ridge（100×10 展平）。
- 评价：MAE/RMSE/R²（总体 + 每 horizon + 逐电芯）。
- 防泄漏：双分支模型 forward 只接收历史 HI/CV/mask；anchor 由最后一轮 HI 估计，**不把 anchor 真实 SOH 作为输入**；persistence 使用 last SOH，仅作参照 baseline；scaler 只用 train；test 只评一次。
- 参考设计（不直接复制，只借鉴结构）：
  - 并行 TCN–Transformer + attention-gated fusion（Frontiers in Energy 2026）；
  - dual-branch global/local + structure-aware attention（MDPI Batteries 2026）；
  - ATCMN：cycle-wise attention + 因果 TCN；
  - ResCNN：SE channel attention + multi-head temporal attention（MATR）；
  - Fusion CNN + multi-head self-attention for MATR SOH（Cell Reports Physical Science 2025）。
- 状态：**完成**。180 电芯，153,842 条有效 CV 序列；train/val/test 窗口 7,736 / 2,836 / 2,511。

**test 结果**（2,511 窗口 / 75,330 点）：

| 模型 | MAE (pp) | RMSE (pp) | R² |
|---|---:|---:|---:|
| 双分支模型 | 0.4529 | 1.8029 | 0.8946 |
| Persistence（使用 last SOH） | 0.4324 | 0.8887 | 0.9744 |
| Ridge（100×10 展平） | 1.6348 | 4.8337 | 0.2423 |

**关键拆分**：

| 子群 | 窗口 | 双分支 MAE | Persistence MAE |
|---|---:|---:|---:|
| 正常协议（CCCT≥20 s 且 CVCT_ratio≤0.9） | 2,344（93.35%） | **0.163** | 0.342 |
| 协议切换（CCCT<20 s 或 CVCT_ratio>0.9） | 167（6.65%） | 4.519 | 1.696 |

- 正常协议分步长 MAE：h1–5 双分支 0.132 / persistence 0.081；h6–10 0.138/0.183；h11–20 0.156/0.336；h21–30 **0.199/0.560**。
- 结论：**正常协议下双分支模型在 h≥6 优于 persistence，长 horizon 优势明显**；协议切换是主要失败源——b2c26/b2c25/b1c44 的 anchor SOH 被低估 13–16 pp（如 b2c26 anchor 321：真实 93.4，预测 77.1）。persistence 使用真实 last SOH，只作参照，不是公平的无标签基线；公平对照 Ridge 明显更差。

---

## 10. 路线 B：PINN / CNN 深度模型（自主深度模型补充对照，PPT 第 86 页）

**定位**：路线 B 是课程“自主深度模型”路线的补充对照，与 Ridge / RF 在相同 split、相同 test 电芯（29,602 循环 / 36 未见电芯）上比较。
输入为每轮 3.60 V CV 段的归一化电流 `I/I0` 64 点序列 + mask（`outputs/cv_sequences/*.npz`，共 180 电芯；中间件未随包附带，可由 `src/features/cv_sequence_extract.py` 从原始 MATR 重新生成）以及同一套 10 维 HI。

| 变体 | 输入 | 物理项 | 说明 |
|---|---|---|---|
| `N2`（CNN） | CV 序列 + 10 HI | 无 | 无物理同结构基线 |
| `B1`（PINN） | CV 序列 + 10 HI | 拉伸指数弛豫重建 + 软单调 + 平滑 + ODE + 范围 | 完整模型 |
| `B2` / `B3` / `B5` | 同上 | 去重建 / 自由解码器 / 去轨迹物理 | 结构消融 |
| `PINN-A`（`A0`–`A5`） | 仅 10 HI | 轨迹物理 | 与同输入 MLP（`A5`）比较 |

**test 结果**（`outputs/pinn_analysis/main_summary_test.csv`，3 seeds 均值 ± 标准差）：

| 模型 | 输入 | MAE (pp) | RMSE (pp) | R² |
|---|---|---:|---:|---:|
| Ridge | 10 HI | 1.9175 | 3.6620 | 0.6157 |
| RF（3-seed ensemble） | 10 HI | **0.3389** | 1.2886 | 0.9524 |
| MLP（= A5，物理全关） | 10 HI | 0.4639 | 1.5504 | 0.9311 |
| PINN-A（fix，3 seeds） | 10 HI | 0.4035 ± 0.0210 | 1.3717 | 0.9461 |
| CNN（N2，3 seeds） | CV 序列 + 10 HI | 0.3707 ± 0.0099 | 1.3618 | 0.9468 |
| PINN（B1，3 seeds） | CV 序列 + 10 HI | 0.3405 ± 0.0148 | 1.2811 | 0.9530 |

**结论**（见 `outputs/pinn_analysis/pairwise_bootstrap.csv`、`ablation_test.csv`、`ablation_bootstrap.csv`、`grouped_test.csv`、`error_attribution.csv`）：

- PINN 与 RF **统计上打平**（ΔMAE +0.0046 pp，95% CI [−0.0567, +0.0653]，p=0.87；按电芯 11/36 更好）；PINN 显著优于同输入 CNN（ΔMAE −0.0326 pp，p<0.001）。
- PINN-A 显著优于同输入 MLP（p=0.007）；去轨迹物理 B5 +0.057 pp（p<0.001）是主要有效成分，去重建 B2 无贡献，range 为空消融。
- 协议切换样本占 9.0%，贡献 PINN 约 63.8% 的绝对误差；主误差源在数据侧（协议切换与低 SOH 尾部），物理项只带来 0.03–0.06 pp 的小幅正则收益。
- 结果表：`outputs/pinn_analysis/`。

训练 / 分析命令（需 PyTorch 与 `outputs/cv_sequences/`）：

```powershell
# PINN-A（A0 主结果 seeds 42/43/44；消融 A1–A5 用 seed 42）
& $PY src\models\pinn_a.py --config configs\pinn_a_fix.yaml --seed 42 --ablation A0
# 路线 B（N2 / B1 / B2 / B3 / B5）
& $PY src\models\route_b.py --config configs\route_b.yaml --seed 42 --ablation B1
# 统计、补充分析与作图
& $PY src\analysis\pinn_stats.py
& $PY src\analysis\pinn_extra.py
& $PY src\analysis\pinn_figs.py
```

---

## 11. 当前状态

- [x] 标签 / 质检 / split
- [x] 10 维 HI + 特征提取（154,231 行，CV 窗口 99.42%）
- [x] Ridge / RF 公共 Baseline
- [x] 自主特征对比 + 特征消融
- [x] test 一次评估（RF MAE 0.339 pp，R² 0.952）
- [x] 失败分析（4 案例 + 协议切换子群）
- [x] EDA Notebook（已执行）
- [x] 训练配置记录（PPT 第 83 页）
- [x] `predictions.csv` / `metrics.csv` / 检查脚本 / git commit
- [x] 100→30 双时序补充实验（test dual 0.4529 pp；正常协议 0.163 pp）
- [x] 路线 B / PINN-A 深度模型 + 结构消融（test：PINN 0.3405、CNN 0.3707、PINN-A 0.4035、MLP 0.4639 pp）
- [x] 6–8 页科研报告 + 6–8 页答辩 PPT（源文件在 `reports/`，单独提交，不随本压缩包）
