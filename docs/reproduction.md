# 测试和复现范围

[返回项目首页](../README.md)

## 可以在离线环境验证什么

| 检查 | 公开版使用的输入 |
| --- | --- |
| 单席协议、合法命令、动作槽合并 | 构造的对战请求和 13 槽概率分布 |
| E3 配对与统计 | 生成无重叠的模拟阵容，调用原赛程函数生成 488 个任务。用合成结果检查交换席位、缺失值边界及轨迹去重 |
| S1 更新与 S1R 重排 | 随机张量和模拟决策序列。检查更新幅度、候选交换时的符号对称性和分叉回合 |
| E5 局内记忆与阶段交接 | 生成 120 个赛程任务，用少量类型关系和临时回执检查重复失败、换人、锁和校验失败 |

[fixtures.py](../tests/fixtures.py) 只给测试提供输入。阵容中的标识符是合成字符串，不能直接交给模拟器。测试中出现的场次数是赛程规模，不代表真实对局战绩。

以下测试需要原始实验文件。未提供对应入口文件时，测试框架逐项显示跳过原因。提供登记文件后，校验会继续核对它引用的依赖。

| 测试 | 所需入口文件 |
| --- | --- |
| `test_design.Design.test_no_leak` | `runs/20261212-01/rosters.json` |
| `test_design.Design.test_equal_budget` | `runs/20261212-01/fixture.json` |
| `test_design.Design.test_seal` | `runs/20261212-01/sources-pin.json` |
| `test_s1.S1.test_schedule` | `runs/S1-20261213/league-pin.json` |
| `test_s1r.Regression.test_schedule` | `runs/S1R-20261213/data-pin.json` |

## 完整实验的外部依赖

历史实验在 Windows x64 上运行。控制脚本使用 Windows 的进程管理和内存查询接口。离线单元测试不启动实验队列，也不连接对战服务器。

- `RUINSIGHT_RELEASE` 指向冻结的 RuinSight 1.0 运行目录，默认是 `local/release`。整局评测依赖其中的裁判、基线选手、原生扩展、固定版本的 Pokémon Showdown 和权重。
- `RUINSIGHT_CACHE` 指向外部实验缓存，默认是 `local/cache/gen9ou-lab`。部分评测使用独立的 Foul Play 运行环境、历史搜索服务、Metamon 以及相应的对手模型。
- 模拟器需要 Node.js。全量训练和评测还需要与历史环境匹配的 PyTorch、外部库、队伍池、登记表和检查点。`requirements.txt` 只列出离线测试所需的包。
- `research/` 保留自研辅助模块的相对布局。历史登记和回执中记录了当时的绝对路径与文件摘要。公开版调整了路径和锁实现，不能直接用它通过旧版本的全部指纹校验。

[复盘模块](../src/e5_audit.py) 可单独读取用户自备的 `local/audit.jsonl`，每行一局，字段包括 `id`、从 0 开始的 `seat`、`log`、`commands` 和 `requests`。它通过 `rqid` 匹配指令和请求。最小输入见 [test_repeat_audit](../tests/test_public.py)。它只做描述性统计，不给训练提供标签。

## 使用自己的数据

本地数据、模型、日志和密钥请放在仓库外或被忽略的 `local/` 目录中。复现实验时使用独立的输出目录和新的登记文件。请不要提交原始请求、对战身份、私人聊天、模型权重或不具备再分发许可的依赖。
