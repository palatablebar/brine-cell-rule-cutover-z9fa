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
- `GET /api/v1/chlor/state`：当前策略版本、修订号、电耗回归权重与冻结状态
- `POST /api/v1/chlor/batches`：提交电解槽微批采样，返回归约摘要、更新权重、针孔预警与提交结果
- `POST /api/v1/chlor/policies/rollback`：按目标版本与期望修订号回滚策略并冻结旧版状态
- `GET /api/v1/chlor/audit`：查询最近检查点与审计事件流

## 4. 数值稳定性与等价要求

- 无论采样按逐条、微批、整批、乱序或跨槽分片切分输入，有效槽位产生的特征矩、未归一化梯度和、参数更新步与预警裁决须保持一致。
- 非活跃槽位（`STANDBY`、`BYPASS`、`PAD`）与异常哨兵读数对均值、方差、损失与梯度贡献严格为零。
- 高基线偏移叠加微小波动时，矩统计与聚合不得因浮点抵消丢失有效精度。
