# 轻量级补充 LAMMPS 算例与闭环预注册前瞻盲测套件（v8 最终完善版）

本套件严格基于论文现有 17 个粗粒化（4:1 Morse 水珠 + FCC 铜）楔槽算例的完全一致力场与时间步长（`dt = 10 fs`），提供独立体相/平板物性标定、有限尺寸与 3 种子正负剪切对称性对照、多种子楔槽统计，以及**闭环防篡改、恢复安全、多批次严格隔离、全量 `DONE` 完整性校验、时间顺序严格先于 NVE 的两阶段预注册前瞻盲测**。

> **当前验证状态诚实说明**：
> - 全部 7 个 `.lmp` 输入脚本的非注释执行代码与已在本地 LAMMPS `10Sep2025` 上全项通过的 v5/v6/v7 版本**逐字节一致**（零力场、几何或 restart 逻辑回退）；
> - v8 在本机（Linux/Bash + Python 3.12）已完成 `bash -n run_all_v8.sh`、全部 7 个 Python 文件 `py_compile`、`verify_preregistration_v8.py`（9/9 哈希通过）以及 `smoke_test_v8.py`（含 10 项真实 Bash `all`/暂停恢复/防篡改测试、严格 `DONE` 完整性拦截测试、多 `RUN_TAG` 隔离测试与重复 seed 报错拦截测试）；
> - 由于生成环境未安装 `lmp`，正式投产前请在目标 Linux/HPC 节点执行一次 `python3 lammps_lint_v8.py --lmp-cmd "lmp" --short-wedge-test`。

---

## 一、v7 → v8 最终收口修复

1. **[P1 已修] `all` 模式补全 `tier1_finitesize` 并加入前置快速失败校验（[run_all_v8.sh](run_all_v8.sh)）**：
   - `all` 分支已改为 `preflight_tier3_check; run_tier1; run_tier1_finitesize; run_tier2; run_tier3`，完整覆盖 `n_sc=16` GK 黏度有限尺寸、3 独立种子 `-0.005 ps⁻¹` 负剪切对称性对照与 `nx_cu=24` 摩擦有限尺寸对照；
   - 新增 `preflight_tier3_check`：使用 `all` 模式时在启动任何 Tier 1 算例之前即刻校验 `--force` 禁令、9/9 预注册哈希与 `EXTERNAL_PROOF`，避免跑完大量算例后才在 Tier 3 阶段报错。
2. **[P2 已修] 后处理默认强制校验所有工况目录 `DONE` 标记（[analyze_supplement_v8.py](analyze_supplement_v8.py)）**：
   - 新增 `assert_batch_jobs_complete()` 并在 `batch_rglob()` 中对每个数据文件双重校验 `(data_file.parent / "DONE").is_file()`；一旦发现缺失 `DONE` 的未完成/中断目录，立即抛出 `RuntimeError` 并列出具体目录，绝不静默跳过或读取半截轨迹；
   - 智能兼容 `PAUSE_BEFORE_NVE=1` 场景：对处于 Stage 1 与 Stage 2 之间干净暂停状态的 Tier 3 目录（含 `DONE_RELEASE` + `prediction_locked_audit.txt` 且无任何 NVE 产物）明确提示跳过，不影响先分析 Tier 1 物性；而对中途崩溃产生部分 NVE 产物的目录照常报错拦截；
   - 提供显式 `--allow-incomplete` 仅用于非发表实时调试（输出明确警告）。

---

## 二、目录结构

```text
lammps_supplement_v8/
├── README_v8.md
├── requirements_v8.txt                     # 最小兼容下界 (numpy>=2.0.0, scipy>=1.10.0, matplotlib>=3.7.0)
├── requirements_v8.lock.txt                # 构建环境精确版本锁定清单 (Python 3.12.16)
├── run_all_v8.sh                           # 闭环防篡改批处理启动器（已纳入 9/9 预注册哈希；all 含全部 4 阶段）
├── lammps_lint_v8.py                       # LAMMPS -skiprun 几何断言 + 两阶段短步长真跑联调脚本
├── smoke_test_v8.py                        # Python 后处理 + DONE 守卫 + 多批次隔离 + 10 项真实 Bash 测试
├── analyze_supplement_v8.py                # 单批次隔离 + DONE 校验 + 唯一键报错统一后处理脚本
├── 01_bulk_properties/
│   ├── in.surface_tension_v8.lmp           # 1A: 表面张力 gamma_CG (3,136 珠)
│   ├── in.bulk_viscosity_gk_v8.lmp         # 1B: GK 体相黏度 (n_sc=13: 2,197 珠; n_sc=16: 4,096 珠)
│   └── in.bulk_viscosity_nemd_v8.lmp       # 1C: SLLOD NEMD 黏度 (Psllod; 支持 +/- srate)
├── 02_flat_wetting_friction/
│   ├── in.flat_contact_angle_v8.lmp        # 2A: 平板 Cu(100) 接触角 (24,325 原子; n_top_cu=4,232)
│   └── in.flat_gk_friction_v8.lmp          # 2B: Bocquet-Barrat 平板 GK 摩擦 (nx18: 5,437 原子, gap=4.746 A)
└── 03_wedge_validation/
    ├── tier3_cases_v8.csv                  # 唯一锁定 Tier 3 工况表（run_all_v8.sh 与预测器共同读取）
    ├── in.wedge_param_v8.lmp               # 楔槽 Stage 1（stop_after_release=1 写出 release_state + dump + restart 后退出）
    ├── in.wedge_nve_restart_v8.lmp         # 楔槽 Stage 2（仅在 5 哈希全部核验通过后从 release_state.restart 启动 NVE）
    ├── predict_from_release_state_v8.py    # 默认自校验 9/9 哈希与工况表、绑定 restart/dump SHA-256 的锁定预测器
    ├── verify_preregistration_v8.py        # 9/9 预注册文件 SHA-256 校验脚本
    ├── pre_registered_blind_predictions_v8.csv
    ├── pre_registered_blind_manifest_v8.json
    └── frozen_model/
        ├── closed_capillary_model.py
        ├── strict_one_third_validation.py
        └── strict_split_parameters.csv
```

---

## 三、集群标准验收与执行流程（无需修改任何锁定文件）

### 1. 安装依赖与一次性验收
```bash
unzip lammps_supplement_v8.zip && cd lammps_supplement_v8
python3 -m pip install -r requirements_v8.txt
bash -n run_all_v8.sh
python3 03_wedge_validation/verify_preregistration_v8.py
python3 smoke_test_v8.py
python3 lammps_lint_v8.py --lmp-cmd "lmp" --short-wedge-test
```

### 2. 分阶段或一键全量运行（均通过 `LMP_CMD_STR` 适配集群核数）
```bash
export LMP_CMD_STR="mpirun -np 16 lmp"
export PYTHON_CMD_STR="python3"

# 方式 A（推荐）：先跑 Tier 1/有限尺寸与对称性/Tier 2，再做外部存证并跑两阶段 Tier 3
bash run_all_v8.sh tier1
bash run_all_v8.sh tier1_finitesize
bash run_all_v8.sh tier2
python3 analyze_supplement_v8.py --root .

# 外部 Git tag / OSF / Zenodo 存证后运行 Tier 3：
export EXTERNAL_PROOF="git-tag:v8-prereg / doi:10.5281/zenodo.XXXX"
PAUSE_BEFORE_NVE=1 bash run_all_v8.sh tier3
# （对释放态与锁定预测做二次外部时间戳后）
PAUSE_BEFORE_NVE=0 bash run_all_v8.sh tier3

# 方式 B：已完成外部存证时，也可直接一键运行全部 4 个阶段（已包含 tier1_finitesize）：
# EXTERNAL_PROOF="git-tag:v8-prereg / doi:..." bash run_all_v8.sh all
```
