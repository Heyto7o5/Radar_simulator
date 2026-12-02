# 仿真器结题等效验证对照与使用边界指南

本文档对应项目（U2230201）研究内容（5）的结题补充需求，清晰界定 `Radar_simulator` 拓展版平台与原版 `radar_simulator_original/echo.py`、受控数值诊断以及公开实测验证之间的**代码归属、适用范围、已知边界与可复现脚本入口**。

---

## 1. 核心验证项与代码归属对照表

| 验证项 | 对应模块 / 脚本 | 版本与程序归属 | 关键定量结果（已核对） | 适用范围与已知边界 |
| :--- | :--- | :--- | :--- | :--- |
| **M1：波束与多地表散射建模** | `backend/radar_platform/unified/antenna.py`<br>`backend/radar_platform/parametric_scattering.py`<br>`tests/test_parametric_scattering.py` | `Radar_simulator` 拓展版统一引擎 | 新增 `gaussian` 波束与原版功率公式误差 $< 10^{-13}$；内置 `ulaby_l_hh`、UAVSAR 1.258 GHz 五类地表 `cosine_power` 预设（干/湿）及玛曲草地预设。 | UAVSAR 预设仅限 1.2175–1.2975 GHz、27°–63° 中角区间；玛曲预设仅限 1.50–1.75 GHz、35°–70°；**禁止近零角（0°–10°）及跨频外推**（运行时严格抛错拦截）。 |
| **M2：统一相干参考尺度与不确定性诊断** | `backend/radar_platform/unified/scene.py`<br>`backend/radar_platform/unified/diagnostics.py`<br>`tests/test_coherent_and_diagnostics.py` | 拓展版统一引擎（对齐导师 `coherent_operator.py`） | 支持 `coherent_reference_spacing_m` 显式物理相干参考面积 $A_c=\ell^2\sec(\text{slope})$，网格加密保持总相干振幅不变；内置理论非相干平均 RD 图、蒙特卡洛 5%–95% 距离波动与格内偏移敏感性诊断。 | 参考尺度 $\ell$ 为模型假设而非实测相干长度；理论平均图适用于独立随机相位极限的数值收玫核查。 |
| **M3：核心数值物理回归防护** | `tests/test_zero_doppler_regression.py`<br>`tests/test_patch_consistency.py` | 拓展版统一引擎回归套件 | 4 块局部非平面地形零多普勒功率占比 $< 1\%$、4/4 主峰精准落在几何预测多普勒格；四象限分块与整算复回波相对差 $< 10^{-5}$；含建筑 DEM BVH 遮挡与暴力法完全一致；27.7 m → 36.3 m 总积分功率遵循 $1/R^4$（误差 $< 0.05$ dB）。 | 局部非平面块一致性与含建筑遮挡测试覆盖配置样本，不等同于任意复杂城区多径/绕射真实电磁解。 |
| **M4：玛曲金属板三方统一性对齐** | `scripts/validation/validate_maqu_plate.py`<br>`tests/test_validation_alignment.py` | 拓展版 `SFCWSession` + 动态脉冲 LFM vs 原版 `echo.py` 核 vs 玛曲实测 | 离线实测（1.50–1.75 GHz，84 频点，27.7 m 校准→36.3 m 留出）：拓展版功率误差 **−0.679 dB / −0.571 dB**，与原版核（−0.716 / −0.609 dB）最大差仅 **0.037 dB**；动态 LFM 衰减 **−4.719 dB**（理想 $1/R^4$ 为 −4.697 dB）。 | 仅验证静态正入射平板距离传播衰减；跨日时延偏置（约 0.458 m）及跨目标二面角幅度迁移（+1.53 至 +2.56 dB）边界仍保留。 |
| **M5a：APR-3 山地航测三方统一性对齐** | `scripts/validation/validate_apr3_mountain.py`<br>`tests/test_validation_alignment.py` | 拓展版统一引擎（13.4 GHz + `gaussian` + `ulaby_l_hh`）vs 原版 `gen_echo` vs APR-3 实测 | 66 扫描正反向留出（沿用冻结偏移 +106.355 m / +79.102 m）：正向 MAE **79.45 m**（原版 91.90 m，常值 345.00 m，$r=0.975$）；反向 MAE **114.36 m**（原版 110.55 m，常值 257.00 m，$r=0.835$）；与原版峰位相关 **0.971 / 0.928**。 | 沿用 L 波段公式作 Ku 代理与 2.5 MHz 带宽；仅证明大尺度地形距离跟随，不主张 Ku 陡坡散射分布精度。 |
| **M5b：固定配置跨地形迁移评估** | `scripts/validation/evaluate_terrain_transfer.py`<br>`tests/test_terrain_transfer.py` | 拓展版统一引擎迁移评估脚本 | 固定 1.258 GHz HH 混合五地表配置，对比平缓与起伏地形：统一曲线在角度聚合口径下误差低估逐地块差异（`per_cell_mae_db > angle_aggregated_mae_db`），并定量输出跨地形总功率/质心距离/RD TV 漂移量。 | 评估中角（27°–63°）统计规律迁移；不含 1 GHz 近垂直实飞端到端整机误差。 |

---

## 2. 明确不纳入拓展版仿真器的外围实验

依据《仿真器分环节等效验证证据链与结题主张论证》，以下实验属于体制外围对照或纯实测基线，**不集成**到 `Radar_simulator` 主平台：
- **CYGNSS 双站卫星引擎**：属于星载双站 GNSS-R 体制适配层，仅用于散射规律跨期分布对照。
- **ColoRadar ASPEN（77 GHz 室内）**：频段/场景与 1 GHz 对地差异过大，且独立序列复验不完整。
- **DTU Rönne 河 LX80 测距 & Sentinel-6A 波形预测**：未调用项目仿真器核心物理模型，仅作外部测距与实测基线参照。
- **玛曲逐地块土壤湿度探针与跨极化模型**：57 天测试未稳定优于训练均值，不列为平台必需输入。

---

## 3. 一键复跑命令

```bash
# 1. 运行新增物理回归与对齐/迁移自动化测试（无需外部数据）
pytest tests/test_parametric_scattering.py \
       tests/test_coherent_and_diagnostics.py \
       tests/test_zero_doppler_regression.py \
       tests/test_patch_consistency.py \
       tests/test_validation_alignment.py \
       tests/test_terrain_transfer.py

# 2. 自检模式运行 M4/M5 脚本（无需外部数据）
python scripts/validation/validate_maqu_plate.py --synthetic
python scripts/validation/validate_apr3_mountain.py --synthetic
python scripts/validation/evaluate_terrain_transfer.py

# 3. 接入本地离线实测数据运行三方统一性对齐（需指定离线数据目录）
python scripts/validation/validate_maqu_plate.py \
  --maqu-dir "/path/to/等效实验/实测验证/玛曲反射建模/核对结果/金属板跨距离留出" \
  --output .runtime/maqu_plate_alignment.json

python scripts/validation/validate_apr3_mountain.py \
  --apr3-legacy-dir "/path/to/逐级验证/公开观测来源核查/APR3_配对核查/原版回波实测检验" \
  --apr3-geom "/path/to/逐级验证/公开观测来源核查/APR3_配对核查/条件距离检验/independent_geometry.npz" \
  --output .runtime/apr3_mountain_alignment.json
```
