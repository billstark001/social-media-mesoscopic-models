# Moving 性能工作交接：2026-12-12

按用户最新要求，已收尾并暂停优化。本分支保存此前未提交的 round1 修复及本轮
round2 修改、测试、可移植复现输入和实验记录。没有合并或推送 main。

基于本仓库 main 的 `a65155a5d6e3b151c2e47c1460f691791b3d5ae8`。
本轮研究于 2026-12-12 19:01 JST 开始，约 20:40 JST 收到暂停交接指示。
最后收尾的优化是“归一化分母恰好等于 1 时省略除法”。未降低 Q33、剪去正尾、
合并有限计数组合、增大 alpha，或改变停止协议／数值表示身份。

## 已进入代码

| 路径 | 最终行为 |
|---|---|
| `internal/movingmoment/incoming_sort.go` | 稳定 MSD8 radix 排序原始 uint32 索引，保留同 X 顺序及 ±0；16 B/packet 索引 scratch，record 仍为 48 B |
| `moments.go`、`compression_workspace.go` | 单／双位置免排序；非负 Neumaier 求和；正常数 Frexp 位提取；单元素组与单位置累加简化；一位置矩计算合并；完整保留下溢处理 |
| `kernel.go` | pre/post mass 的相同累加器复用；有限计数和 packet 的单位归一化跳过 `/1`，非单位及非有限情况仍执行原除法 |
| `state.go` | 严格零质量源行按 8 项位模式扫描，错误优先级及正项归约次序不变 |
| `numerics/positive_transport_workspace.go` | 私有 scratch 按前次实际写入行清理；密集时连续清理；输出矩阵仍完整清零；保留零节点入边及节点乘积下溢但边非零的列 |
| `numerics/sparse_gram.go` | 仅在 Gonum v0.15.1、匹配模块 checksum、无 replace、当前选中具体 Gonum 实现时，按原 64 项 K-block 归约计算稀疏行；其余情况使用原 `RowGram` |
| `stationary_step.go` | 一次真实验证步之后，仅完整 X/m/E 和全部 36 个累计诊断均逐 bit 不变时建立缓存；每次核对 config/H/quad、状态、缓冲区和后端，重新生成有所有权的 ledger/transition 输出 |
| `kinetic/moving.go` | 完整坐标轴逐 bit 不变时复用观测几何 |
| `kinetic/statistics/plan.go` | 私有距离索引改用精确 float 位键的 uint64 map；保持全部距离／零支撑／参考分布，显式保留 NaN 查找失败语义 |
| `kinetic/moving_budget.go` | 计入新的索引、私有输运元数据、完整固定点缓存与 quad/ledger 副本 |
| `smp_meso_bindings/runner_utils.py` | 原生中断码正确传播；取消子进程先于 executor 等待；有界 EOF 等待及回调错误传播 |

固定点复用的审查曾发现真实的别名反例：degree-one 时令 Mass 指向 Edge 行，
第一次真实步后下一缓存步会隐去原实现的错误。现在在真实步前、缓存建立后及
每次复用时都检查存储独立性，另保留原始状态缓冲区身份检查和永久回归。
有任何累计下溢事件使诊断变化时，仍逐次执行真实物理步；不批量乘算诊断增量。
回调总会执行真实步。公开输出被编辑或旧 destination 被修改也会回退。

`PositiveTransportWorkspace` 零值可用，首次使用后不得复制；当前 Solver 持有
同一实例。浮点位比较的 unsafe 仅构造只读 byte view，区间检查不将 uintptr
转换回指针，并通过 race/checkptr 所覆盖的测试。

## 证据和结果的边界

round1 已完成的完整公共请求对照有 14 项，包含 2000 步 Opinion4；原图首项的
10 步中位数约 9.08→4.55 秒，晚期全观测 1000 步约 2.66–2.74→0.93–0.94 秒。
原始数据在 `round1/`。这些是相对于原始 a65155a 实现的结果。

round2 的 `round2/final-serial.json` 有 **15 个已完成、原始 JSON 完全一致**的
请求，只替换 diagnostics.elapsed_seconds；基线为已接受的 round1。该组固定
在 logical CPU2。代表性结果：B81 HK Random 12.60→10.75 秒，Opinion4
14.11→11.43 秒，Structure4 23.46→15.13 秒；B41 Opinion4 2000 步
161.01→124.24 秒。短 DD／五步快照案例有噪声或轻微回退，不应宣称统一倍数。
这些记录对应最终 `/1` 收尾前的 C 二进制；该收尾另有独立位级证明与最终 smoke。

另有分路径、不同阶段的测量，不可把它们相乘当成最终总体加速：

- 实际 HK packet 排序比 round1 归并约快 2–2.6 倍。
- 距离几何更新约快 1.5–2 倍。
- 稀疏私有输运核约为 round1 的 3–4 倍速度；稠密情况保留连续清理。
- 一个仍演化的 B241 Structure 案例 3.829→2.104 秒，三个 Structure 公共请求
  原始 JSON 均一致。该优化的 913 个有效矩阵组合逐位比较通过。
- `/1` 收尾对含子正常数的单位归一化行约快 26–38%；普通和非单位行基本持平。
  实际初始 B81/B241 及保存态约 77.8% packet 使用单位分母。没有完成该最后
  三行级改动的整条长轨迹性能测量。

全程存在温度／调频及部分短微基准噪声。各报告记录线程／affinity 条件；
不要将 per-kernel 数字当作 12 并发整批耗时的结论。

### 未完成，不能用来计算加速或一致性

原图 B241／HK／epsilon=.2／r=0／alpha=.02 的 2000 步压力实验：
round1 基线完成耗时 **748.593504 秒**，候选尚在计算时收到暂停要求并终止。
它不在已完成的 15 项比较中，不能声称候选 2000 步一致或给它加速倍数。
见 `round2/paused-pressure-run.json`。后续 tail/late-stop 的旧阶段 smoke 在
`candidate-a-smoke.json`；最终收尾 smoke 单独记录。

`throughput.py` 曾准备但没有执行；当前没有经过实验验证的 4/8/12 进程配置
推荐。未启动 G 盘整批研究任务，原有 G 盘脚本、证据和 build manifest 未改写。

## 最终检查

- `go test ./...`：通过。
- `go test -race ./internal/movingmoment ./numerics ./kinetic/statistics -run
  'Test(Stationary|UnitNormalizer|CollectUnitNormalizer|Incoming|CompressionWorkspace|CompressionRecord|CompressionWorker|Sparse|PositiveTransport|Distance)' -count=1`：通过。
- 全部 Python bindings tests：33 passed，26 subtests passed。
- 最终 handoff 二进制的四个完整 smoke（figure-prefix、tail-e04-200、late-1000、
  late-stop）均与 golden 原始响应哈希一致，见 `final-smoke.json`。这次仅作
  正确性收尾，未与基线成对计时，不用于声称最终总体加速。
- 压缩与 round1 的 20,000 份完整结果位比较；100,000 乘积拆分；262,144 个
  补偿求和状态比较；完整几何和所有观测量 oracle；原生中断回归均通过。
- `/1` 收尾：10k 原始 kernel、10k 概率／NaN、10k binomial、100k 有限 IEEE
  真正硬件除法编码比较通过。
- 同一可信 OpenBLAS 的 6 个完整公共请求与 round1 原始 JSON 一致。收尾后又
  通过 OpenBLAS 锁定线程的单位除法测试及 15 步正尾 Structure 原始响应比较。
  见 `round2/openblas-*.json` 和日志。动态库未提交，原 G 库文件保持不变。

## 可移植复现

`requests.jsonl.gz` 含 19 个完整编码输入，不依赖原 G 盘 NPZ 或 Python 模型包。
`golden-output-sha256.json` 含 18 个已有阶段的通过结果；压力长案例没有 golden。
`compare.py` 只用 Python 标准库，默认四个 smoke；每个调用后立即持久化耗时及
hash，避免候选中断时丢掉已完成基线。

```powershell
go build -o "$env:TEMP/smp-moving-current.exe" ./cmd/smp-kinetic
python docs/performance/2026-12-12-moving-handoff/compare.py "$env:TEMP/smp-moving-current.exe"
```

旧 golden 来自 Windows amd64、Go1.27.4、pure Go；如果工具链／平台不同，
建议从 `round1-baseline-source.zip` 解出原 169 文件快照，使用相同工具链构建两端：

```powershell
python -m zipfile -e docs/performance/2026-12-12-moving-handoff/round1-baseline-source.zip "$env:TEMP/moving-round1-source"
# 在解出目录运行 go build -o <baseline.exe> ./cmd/smp-kinetic
python docs/performance/2026-12-12-moving-handoff/compare.py <current.exe> --baseline <baseline.exe> --case figure-prefix --case tail-e04-200
```

`--all-validated` 运行已有 golden；`--list` 列举输入。压力案例需显式
`--case figure-long-2000 --timeout 1200`。baseline 源码归档的每个文件已按
`round1-baseline-sha256.json` 验证。没有将测试二进制或 native DLL 放进分支。

## 伴随的另一个仓库改动

`extended-hk-model` 的原有 Python Ctrl+C 修复保留在其工作区，未替它改写 main
或另推第二个分支；为满足单一交接分支，完整四文件改动附在
`extended-hk-model-interrupts.patch`，基准 commit 记录于 companion-base.json。
新 checkout 可在该仓库执行 `git apply <patch>`；本机已经应用，勿重复套用。
相关生命周期／resume／persistent 套件此前 175 passed。

论文仓库原来已有的其他未提交修改完全保留。此处只复制本任务证据。

## 接手建议

1. 首先阅读本文件及 `round2/compression-arithmetic.md`、`sorting-notes.md`、
   `transport-validation.md`、`stationary-native-audit.md`。
2. 若继续，应先完成压力长案例并按阶段 profile 正尾／packet 数；当前没有
   epsilon=.2 的最终长时速度证据，不应只优化容易固定的 epsilon=.8 晚态。
3. 32B record、AoS accumulator、跨步排列缓存、自定义距离 hash、generic endpoint
   coupling 都留在实验，没有进代码。32B 方案发现过最小正规数边界双重舍入
   反例，修正后时间收益仍不足；不要直接恢复未经保护的 absolute-product 重缩放。
4. 固定点、精确零行和排序优化保持原方案；product-E、计数组合合并、减少 Q
   等另有浮点轨迹／方法身份问题，不应悄悄混入同一表示。
