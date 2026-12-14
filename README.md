# RuinSight 2.0 · 四灾妙算

RuinSight 研究 Pokémon Showdown 第九世代 OU 单打中的决策问题。模型只能看到己方请求和公开战况。它如何比较出招与换人？当两种策略在同一回合做出不同选择，怎样判断后续结果是否可比？

Research code for Gen 9 OU singles. Run the offline example and tests on a CPU with synthetic inputs. Full matches and historical training runs require separate, unpublished assets.

## 跑一个回合

使用 Python 3.12，在仓库根目录执行。示例只需要 NumPy，无需账号、模拟器或显卡。

```sh
python -m venv .venv
```

在 Windows PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`，在 macOS 或 Linux 中执行 `source .venv/bin/activate`。然后运行

```sh
python -m pip install numpy==1.26.4
python examples/choose.py
```

[示例](examples/choose.py)给出四个可执行动作槽。其中两个槽都代表 `move 1`，各占 0.26。单个槽的最高概率是 `move 2` 的 0.38。排除无效槽的 0.01 后，把相同命令的概率相加并重新归一化，`move 1` 的概率约为 0.5253。示例分别传入两种确认状态，最后两行应为

```text
Confirmed=False: move 2
Confirmed=True: move 1
```

## 运行测试

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试使用 CPU。只想检查单席请求、重复请求和动作确认时，可直接运行 `python tests/test_decision.py`，只用 Python 标准库。请保留 Python 的断言检查。

公开版用合成阵容运行 E3 和 E5 的赛程生成与统计测试，另用小型属性表测试记忆逻辑。首次检出时，5 项需要历史文件的检查会显示 `skipped`。详见[测试和复现范围](docs/reproduction.md)。

## 从哪里读起

| 研究问题 | 代码入口 | 检验方式 |
| --- | --- | --- |
| 如何避免把未执行的动作写入历史？ | [decision.py](src/decision.py) | 确认后再写入。拒绝、迟到和重复请求分别处理 |
| 增加同样多的候选时，应优先考虑哪些动作？ | [screen.py](src/screen.py) · [bridge.py](src/bridge.py) | 比较按先验、随机和优先换人的提名，在匹配条件下续局 |
| 如何学习合法动作分布？ | [s0_collect.py](src/s0_collect.py) · [s0_network.py](src/s0_network.py) | 比较线性、逐招网络和 Transformer，分别显示与隐藏先验 |
| 改变策略后，怎样比较整局得分？ | [e3_design.py](src/e3_design.py) · [e3_report.py](src/e3_report.py) | 固定同一阵容和种子，交换席位。技术失败和截尾单列 |
| 哪些接近的决策值得重排？ | [s1_train.py](src/s1_train.py) · [s1r_fit.py](src/s1r_fit.py) · [s1r_arena.py](src/s1r_arena.py) | 比较策略更新与前两招重排，检查分叉回合的对手响应 |
| 同局里能否少做重复无效的动作？ | [e5_memory.py](src/e5_memory.py) · [e5_play.py](src/e5_play.py) | 追踪已经公开的免疫、失败、换人和太晶状态 |

## 发布范围

仓库包含 2.0 研究源码、测试、示例和 [research](research/) 下的自研辅助模块。辅助模块负责单席输入校验、历史实验接口、搜索和评测。完整对战还依赖冻结的 1.0 运行环境、外部模拟器、基线模型及实验数据。本仓库不随附这些资产，也不提供在线对战客户端、私服、原始战报或账号配置。

## 许可

仓库中的原创代码按 [MIT License](LICENSE) 发布。外部程序、模型和数据各自遵循原有许可。RuinSight 是独立研究项目，与 Pokémon 品牌及 Pokémon Showdown 没有官方隶属关系。
