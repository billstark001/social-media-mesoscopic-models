# Moving 性能与中断修复实测（2026-12-12）

直接修改 `social-media-mesoscopic-models` 的 `main` 工作区，基线为
`a65155a5d6e3b151c2e47c1460f691791b3d5ae8`。同时修复
`extended-hk-model/main` 的 Python 任务调度。没有 commit。

## 实际修复

1. **通用 packet 稳定排序。** CPU profile 中旧排序约占 B81 HK 单步的
   72%。比较了旧版原地稳定排序、带原始序号的间接 pdqsort、全缓冲归并、
   半缓冲归并，采用半缓冲稳定归并。相同 X 的原始记录顺序保留，包括 ±0；
   原有矩、概率、quantile coupling 的累加顺序不变。
2. **单／双位置压缩。** 所有记录确实位于这些支撑时，直接按稳定分组顺序
   遍历。零质量／零概率记录如果位于其他位置，仍走通用排序。
3. **去掉重复清零。** scaled record 写入时完整初始化，避免每步先写零、
   随后覆盖同一块 48-byte record arena。
4. **精确观测几何缓存。** `kinetic/moving.go` 仅在完整 X 数组的 binary64
   bits 改变时更新观测几何，保留独立副本和待更新状态。±0 改变也会失效。
   物理步进、停止检查、记录和累计诊断继续按原计划执行。

没有降低 Q33、删去正尾质量、合并概率 packet、改变 confidence、增大 alpha、
缩短生产停止协议，或引入新的数值表示。

归并缓冲由全步统一 arena 分片给各 bin，最多为 packet 数的一半，避免每个
worker 单独保留历史峰值。请求预算由每个最坏 packet 的 144B 调整为 168B。
B241／Q33 的额外最坏 scratch 是 67,189,248B（约 64.1 MiB）；脚本的 1 GiB
请求预算继续通过验证。这是接受预算，并非 RSS 硬上限。

## 中断与同类挂起

Windows 原生 Ctrl+C 退出码 `3221225786`（有符号形式 `-1073741510`）原先
被 `run_tasks` 当作普通 `CalledProcessError` 重试。现在统一识别该退出码、
POSIX SIGINT／SIGTERM 和 shell 130／143，中断会取消整批、回收正在运行的
子进程，并阻止 retry 和剩余任务启动。

同轮修复了并行 bindings 先等待 executor、后取消 native 子进程的挂起；
按完成顺序处理 worker；进度回调／格式错误正确传播；stdout EOF 后的状态
等待有界；取消回调失败仍执行进程清理；隔离进程等待继续响应取消。
Persistent SMP adapter 复用同一退出码识别规则。

新增真实 Windows 测试让子进程调用 `ExitProcess(0xC000013A)`，通过实际
Popen、JSONL／binary 传输及调度，验证没有 retry、下一任务未启动。

## 性能与一致性证据

本机 Windows amd64、i7-11800H（8 核／16 逻辑处理器）、约 64 GiB RAM，
Go 1.27.4。公共请求对照固定 pure Go、`GOMAXPROCS=1`、压缩／输运各 1 worker。
每个请求从完全相同的初态开始。时间使用 native diagnostics 的 elapsed。
单进程数据不能直接换算 12 并发的整批完成时间。

`before-serial.json` 与最终 `after-serial.json` 覆盖 14 个完整公共请求：
HK／Deffuant、Random／Opinion4／Structure4、B81、B241、小 confidence，
以及原 G 盘记录的中间／最终 X/m/E。另有 B41 Opinion4 的 2000 步轨迹。
原生数组、快照、停止信息、累计 ledger 和其他响应字段整体比较，仅排除耗时。
小网格请求显式使用 alpha=.01、q/alpha=2；保存态请求保留原记录的 alpha=.02。

最终版的完整请求对照如下；14 项全部一致。首轮只加排序与清零优化的
独立记录另保存在 `after-sort.json`，可查看不同路径的测量。

| 请求 | 旧版 | 最终版 |
|---|---:|---:|
| B81 HK Random，60 步 | 16.34s | 7.76s |
| B81 HK Opinion4，60 步 | 17.74s | 8.23s |
| B241 HK epsilon=.2，10 步 | 14.62s | 6.78s |
| B41 HK Opinion4，2000 步 | 200.77s | 92.83s |

原图计划第一项（B241、HK、epsilon=.2、r=0、alpha=.02）另外交错运行三次：
截断为 10 步后，旧版 9.08／9.73／9.06s，最终版 4.55／5.43／4.11s，
中位数 9.08→4.55s，约 2.00 倍。六次响应在仅替换 elapsed_seconds 后，
原始 JSON 文本 SHA256 完全一致。详见 `figure-first-paired.json`。
4 worker 的 B241 uniform、中间态和晚态三个公共请求也与单 worker 基线一致，
记录在 `after-workers4.json`；这项用于检查执行确定性。

五步、带大量完整快照的晚态请求存在较大的固定开销和计时波动。因此又取
原 B241／epsilon=.8／Random／r=0 晚态，关闭快照，推进 1000 步，每 5 步
记录标量，交错执行旧／新版。启用 polarization、homophily、节点／边能量时，
精确几何缓存将最终复测的约 2.66–2.74s 降至 0.93–0.94s，约 2.9 倍。
只做物理推进时约 0.71–0.79s，两版处在相同量级；缓存的收益来自省去重复观测几何。
其 CPU 占比从约 62% 降至不足 1%。见 `late-sparse.json`、`profile-repro.md`。

排序后仍有有限计数组合、GH packet、补偿求和和共同边输运的实际成本。
新 profile 中归并约占 38%、补偿求和约占 26%；进一步合并混合分量或
利用 product-E 不变量，需要单独处理浮点归约与方法身份，未混入本次修复。

## 验证

- `go test ./...`：全仓通过。
- `CGO_ENABLED=1 go test -race ./internal/movingmoment -run
  'Test(Incoming|CompressionWorkspace|CompressionWorker|CompressionRecord)'`：通过。
- Python 调度、resume、binary storage、persistent、生命周期和 ETA 相关套件：
  175 passed。
- 全部 meso Python tests：33 passed，26 subtests passed。
- 独立稳定排序逐字段 bits 对照、16 组完整压缩结果指纹、工作区复用、
  奇数 bin 分片、多 worker、signed zero、零权离支撑和下溢回归均通过。

`compare_solver.py` 可重做公共请求对照；`compare_figure_request.py` 取原计划
第一项 epsilon=.2／r=0，保留物理参数，将时域缩至 10 步，交错执行三次。
后者比较去掉耗时后的原始 JSON 文本，连 scalar 的负零拼写也保留。
`late_sparse_profile.py` 同样比较去掉耗时后的原始 JSON。
最终晚态复测的三种观测设置均通过该原始文本一致性检查；先前 profile 期间的
独立计时另保留在 `late-sparse-profile-run.json`。
`source_changes.json` 记录工作区文件的 SHA256；基线和候选二进制保留在本机
临时目录 `C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212`，没有纳入论文。

## 原脚本如何使用新源码

原 `G:/theory-main-figures/20261212-moving-b241-1g` 没有改写。其 run manifest
锁定 Go 源码哈希，resume 会拒绝新源码并恢复原来的已验证二进制。

已准备新入口：

```powershell
& 'D:/Research/extended-hk-model/.venv/Scripts/python.exe' 'G:/theory-main-figures/20261212-moving-b241-1g-optimized/run.py'
```

新入口保留原物理参数、选择、1 GiB 预算和默认并发 12，新增可选
`--concurrency`。OpenBLAS 模式验证并复用原目录的 native library。
`--plan-only` 已通过：840 measure、324 matched（288 micro +36 pair）、36 fixed。
尚未启动整批生产任务；以后继续使用同一新入口 resume。后续再次修改 Go 源码
时仍需新的运行目录，以保留每批结果的来源。
