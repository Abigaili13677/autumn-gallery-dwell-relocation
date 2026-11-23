# 科技馆参观路径分型与展项迁位复盘

科技馆的家庭定位、场馆动线条件、人工停留抽记和展项迁位计划。 `data/` 中的记录均为虚构业务数据。

分析环境使用下列锁定依赖。在新的 Python 3.11.2 虚拟环境中执行如下安装命令。

```bash
python3 -m pip install -r requirements.txt
```


在仓库根目录核验资料格式、键值与关联记录。

```bash
python3 -m unittest discover -s tests -v
```

各表来源及字段约定见 [资料约定](data-contract.md)。

## 运行分析

端到端分析（读取 `data/`，写出 CSV 明细与 Markdown 报告到 `outputs/`）：

```bash
python3 -I run_analysis.py --data data --out outputs
```

分析包位于 `src/museum_analysis/`，推断链与证据口径见 [方法说明](METHOD.md)。
主要输出：

- `family_episodes.csv`：家庭级停留/经过/排队/整场参与、空档解释与分型；
- `spotcheck_validation.csv`：独立人工记录对判定的一致率与 Wilson 区间；
- `cluster_profiles.csv`、`type_distribution.csv`：分型画像与跨期分布（含 drift）；
- `zone_evidence.csv`：受欢迎度/等待替代/外溢重复认定的三向归因；
- `window_loads.csv`：15 分钟窗在场家庭、排队与外溢承载；
- `plan_gates.csv`、`plan_pressure.csv`：三个方案的双保底核准门槛与同窗压力；
- `trial_review.csv`、`report.md`：试行方案复盘结论与汇总报告。

`tests/test_analysis.py` 覆盖可达性封闭边、家庭不重复计数、排队直证优先、
分型可重复性与留出日稳定性、外溢剥离、方案门槛与复盘判定。

