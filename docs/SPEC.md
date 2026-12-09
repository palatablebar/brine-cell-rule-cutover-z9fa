# 技术规范与接口契约（SPEC）

## 1. 领域输入契约

单条电解槽读数 `BrineCellReading` 描述一个时间窗内的单槽运行采样：

| 字段 | 类型 | 含义 | 约束 |
| --- | --- | --- | --- |
| `reading_id` | `str` | 采样唯一标识 | 非空，参与规范排序键 |
| `bank_id` | `str` | 电解槽列号（如 `BANK-A`） | 非空 |
| `cell_slot` | `int` | 槽位编号（`1..N`） | 非负整数 |
| `event_ms` | `int` | 采样时间戳（毫秒） | 须落在 `[window_start_ms - allow_late_ms, window_end_ms]` |
| `brine_nacl_gpl` | `float \| None` | 精制盐水氯化钠浓度（g/L） | 哨兵值（如 `-9999.0`）或非有限值将被隔离 |
| `impurity_ppm` | `float \| None` | 钙镁等杂质总含量（ppm） | 同上 |
| `current_density_ka` | `float \| None` | 电流密度（kA/m²） | 同上 |
| `cell_voltage_v` | `float \| None` | 单槽电压（V） | 参与针孔压降漂移检测 |
| `caustic_pct` | `float \| None` | 阴极液烧碱质量分数（%） | 同上 |
| `dc_kwh_per_ton` | `float \| None` | 直流电耗目标值（kWh/t-NaOH） | 回归监督目标 |
| `slot_state` | `str` | `ACTIVE` / `STANDBY` / `BYPASS` / `PAD` | 非 `ACTIVE` 槽位掩码权重恒为 `0` |

## 2. 版本传播与事务语义

1. `chlor_policy_wal` 维护当前生效策略快照 `PolicySnapshot`（含 `policy_version`、`revision`、`brine_target_gpl`、`impurity_limit_ppm`、`voltage_drift_mv_limit`、`clip_norm`、`learning_rate`、`l2_reg`、`allow_late_ms` 及检查点权重）。
2. 每批次接入前读取同一版本快照，并将 `(policy_version, policy_revision, checkpoint_digest)` 向下游依次透传至 `brine_feature_norm`、`membrane_shard_red`、`caustic_grad_step` 与 `pinhole_leak_gate`。
3. 策略回滚或迟到批次撤回时，被覆盖的版本与修订号进入冻结集合；任何基于陈旧版本计算得到的聚合结果在 `pinhole_leak_gate` 阶段被冻结拦截，不会污染最新检查点。
4. 写入持久化账本时启用 SQLite WAL 与 `BEGIN IMMEDIATE` 事务，并校验 `expected_revision` 与 `payload_digest`：相同 `batch_id` 与相同摘要重放返回去重结果且不递增修订号；修订号不匹配返回冲突错误。

## 3. HTTP API 端点

- `GET /healthz`：服务存活与数据库连通状态
- `GET /routes`：已注册路由清单
- `GET /api/v1/chlor/state`：当前策略版本、修订号、电耗回归权重、冻结状态与影子试算状态
- `POST /api/v1/chlor/batches`：提交电解槽微批采样，返回归约摘要、更新权重、针孔预警、提交结果及候选规程影子试算段
- `POST /api/v1/chlor/policies/rollback`：按目标版本与期望修订号回滚策略并冻结旧版状态
- `GET /api/v1/chlor/audit`：查询最近检查点与审计事件流
- `POST /api/v1/chlor/shadow/register`：注册候选规程（新盐水基准/压降门限等），进入并行影子试算
- `GET /api/v1/chlor/shadow/state`：影子试算阶段、负荷带覆盖、预算熔断与最近回放结论
- `POST /api/v1/chlor/shadow/takeover`：系统门控接管尝试；覆盖不足或回放越界/超差时返回 `409 SHADOW_NOT_READY`
- `POST /api/v1/chlor/shadow/abort`：中止候选规程并将其版本写入冻结表
- `POST /api/v1/chlor/shadow/replay`：立即执行回放校验；越界或超差时未接管则中止候选、已接管则自动回滚旧版

## 4. 数值稳定性与等价要求

- 无论采样按逐条、微批、整批、乱序或跨槽分片切分输入，有效槽位产生的特征矩、未归一化梯度和、参数更新步与预警裁决须保持一致。
- 非活跃槽位（`STANDBY`、`BYPASS`、`PAD`）与异常哨兵读数对均值、方差、损失与梯度贡献严格为零。
- 高基线偏移叠加微小波动时，矩统计与聚合不得因浮点抵消丢失有效精度。

## 5. 双版规程并行试算与接管语义

1. **并行试算**：注册候选规程后，`POST /api/v1/chlor/batches` 同步执行正式路（当前生效规程，唯一可写 WAL 检查点）与影子路（候选规程，纯内存试算）。响应体 `shadow` 段返回候选规程的试算权重、试算损耗、试算预警与负荷带计数。
2. **接管前隔离**：影子路在正式提交完成后运行，不写入 `batch_commits`、`checkpoints`、`ledger_state`；影子路异常被捕获并降级为 `deferred`，绝不影响正式结果。多列（多 BANK）并发提交时，正式提交经协调器锁串行化，影子计数与正式结果均与串行执行等价；幂等重放批次不重复计入影子覆盖。
3. **系统门控接管**：候选规程须满足 (a) 低/中/高负荷带（按电流密度分带）试算样本数均达到 `min_samples_per_band` 且至少完成 1 个影子批次；(b) 回放校验通过。任一条件不满足时，即使检修排班催促（手动 `takeover`）也返回 `409`，由系统决定接管时机；`auto_takeover` 开启时覆盖跑齐且回放通过即自动接管。
4. **回放校验**：对试算期间保留的已准入读数，按候选规程顺序重放并步进检查点，执行三类判定——切批/整批/乱序/分片五态等价（含 1e9 大偏移副本，容差 `replay_parity_tol`）、直流电耗估值物理边界（`kwh_estimate_floor/ceiling`，越界即失败）、候选损耗相对正式损耗比值上限（`replay_max_loss_ratio`，超差即失败）。
5. **恢复旧版**：回放越界或超差时——未接管则中止候选并将其版本写入冻结表（正式规程保持不动）；已接管则自动 `rollback_policy` 恢复接管前版本并冻结候选版本。接管后正式批次继续留样，供持续回放监督。
6. **接管后语义**：换膜预警门限（`voltage_drift_mv_limit`）等全部参数随新版生效；每批五态对拍继续把关大偏移样本切批与整批的数值等价。
7. **资源上限**：双路耗时以 `DualRunBudget.max_elapsed_ms` 为现网上限，影子路超时计一次预算越限，连续越限达 `max_breaches` 次即熔断（后续批次影子试算延迟执行，正式路不受影响）；`dual-bench` 以现网单路为基线核对双路耗时比与峰值内存比（默认上限均为 2.0）。
