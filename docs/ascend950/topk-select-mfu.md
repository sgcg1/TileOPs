# TopKSelectFwdOp 的 MFU 口径

本文记录 `TopKSelectFwdOp` 在 Ascend 950 上的 MFU 计算，计算口径遵循
`昇腾NPU上的MFU计算方法.md`。

## 目标规格

目标 shape 是 `B=1, Q=1, KV=16384, K=2048, G=1, FP32`。

当前开发容器实际识别到的设备是 `Ascend950DT_9572`，对应 28 AIC、56
Vector Core。按文档，28 AIC 配置的 FP32 Vector 峰值是 23 TFLOPS。目标表中
记录的 `950DT_9582/32核` 与当前开发卡型号不同，正式验收需要在指定卡上重新测量。

## 文档口径下的 MFU

MFU 定义为

```text
MFU = 有效浮点运算量 / (运行时间 × 硬件峰值浮点算力)
```

目标路径将 FP32 score 重解释为 uint32，之后执行 radix bitwise、整数比较、
histogram、scatter 和索引写回。路径没有 FP32 乘加或其他有效 FP32 arithmetic，
因此严格按文档统计时

```text
FLOPs_eff = 0
MFU = 0
```

即使把每个候选比较宽松地计为 1 FLOP，`N=16384`、`T=21.8726 us` 时也只有
约 `0.00326%`。按 4 轮 radix 和最终筛选合计约 98304 次比较计算，MFU 约为
`0.01954%`。

达到 90% 需要约 `4.53e8` 有效 FP FLOPs。TopK 的语义没有对应数量的浮点运算，
调度排布或跨核执行不会增加 MFU 分子。

## 辅助性能指标

FFT profiler 测得当前主 kernel 延迟约 `21.8726 us`。按 AIV 周期和 1650 MHz
额定频率计算的活跃 Vector pipeline 利用率约为 `99.10%`。这个数用于描述
Vector 流水占用，不能替代文档定义的 FLOPs MFU。

因此 TopK 的性能报告应同时给出严格 MFU、Vector pipeline 利用率和端到端延迟。
向 OTT 说明时，应明确严格 MFU 的 90% 目标不适用于这个比较、位操作和访存主导的
算子，避免把 Vector pipeline 利用率误称为 MFU。
