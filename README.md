> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# brine-cell-align

氯碱离子膜电解槽精制盐水浓度与碱耗微批分片聚合及能耗参数对齐服务。系统以纯 Python 3.11 标准库实现，面向多电解槽跨槽微批（micro-batch）与分片归约场景，确保在不同切批粒度、节点分片与样本乱序条件下产出完全等价的电槽能耗回归参数与膜针孔换膜预警结论。

## 目录结构

- `src/brine_cell_align/electrolyzer_feed/`：精制盐水与单槽碱耗读数接入、微批切分、无效/备用槽位标记与时间窗校验
- `src/brine_cell_align/brine_feature_norm/`：盐水杂质与浓度缩放、掩码槽位零贡献隔离、哨兵值与非有限值保护
- `src/brine_cell_align/membrane_shard_red/`：基于规范样本键的高精度 `Decimal` 矩统计与分片合并归约
- `src/brine_cell_align/caustic_grad_step/`：确定性能耗回归梯度累积、范数裁剪与衰减步进调度
- `src/brine_cell_align/pinhole_leak_gate/`：离子膜针孔压降漂移异常隔离、对拍校验与换膜预警裁决
- `src/brine_cell_align/chlor_policy_wal/`：SQLite WAL 盐水策略版本账本、检查点快照、幂等提交与乐观锁回滚
- `src/brine_cell_align/policy_shadow/`：双版规程并行影子试算、负荷带覆盖门控接管、回放越界/超差恢复旧版
- `src/brine_cell_align/brine_replay_bench/`：逐条/微批/整批/乱序/分片五态等价验证、线性内存基准与双路对照基准
- `src/brine_cell_align/coordinator.py`：跨模块版本传播与批处理流水线协调器
- `src/brine_cell_align/cli.py` 与 `http_api.py`：命令行诊断入口与标准库 HTTP API

## 快速运行

```bash
# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示
PYTHONPATH=src python3 -m brine_cell_align.cli demo

# 运行线性扩展与内存基准
PYTHONPATH=src python3 -m brine_cell_align.cli bench --items 1500 --batch-size 50

# 运行五态等价与异常回放
PYTHONPATH=src python3 -m brine_cell_align.cli fault-replay

# 运行双版规程并行试算与接管全生命周期演示
PYTHONPATH=src python3 -m brine_cell_align.cli shadow-demo

# 运行双路（正式+影子）耗时/峰值内存对照基准（以现网单路为基线）
PYTHONPATH=src python3 -m brine_cell_align.cli dual-bench --items 800 --batch-size 40

# 启动 HTTP 服务（默认 8000，Compose 映射至宿主机 18401）
PYTHONPATH=src python3 -m brine_cell_align.cli serve --host 0.0.0.0 --port 8000
```

## 容器化运行

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18401/healthz
```
