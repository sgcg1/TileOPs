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

## DeviceTime validation on the available 28-core board

The development server reports `Ascend950DT_9572` with 28 Cube cores and 56 Vector cores. It is different from the 32-core `950DT_9582` target. Following the 7/8 normalization rule, the primary scaled case uses `B=1, S=1, S_kv=14336, G=1, top_k=2048, FP32`, with logits `[1, 1, 14336, 1]`, indices `[1, 1, 1, 2048]`, and `ends=14336`.

For this long single-row decode shape, dispatch now selects the existing streaming SIMD kernel. The measurement used 3 warmups, a 1 GiB cache flush before each call, 15 independent NPU profiler windows, and FFTS device-interval union parsing. DeviceTime was `0.0209296 ms` (`20.9296 us`) on average, with samples from `20.624` to `23.058 us`. This is below the `0.0229 ms` target.

For the literal proportional case, `S_kv=14336` and `top_k=1792` also select streaming SIMD. A fresh public-wrapper run measured `0.0220708 ms` (`22.0708 us`) over 15 windows, with samples from `21.777` to `23.886 us`. The arithmetic mean remains below target, including the first-window startup cost.

## Optimization record for the proportional decode case

The long-window streaming kernel now keeps the result sentinel initialization inside
the short-window branch. A full window overwrites all `K` output entries, so that
initialization is unnecessary. The three window-boundary predicates are also factored
through a static full-window helper at the two long-path scans. The public wrapper selects that specialization
only after checking the runtime `starts` and `ends` values on the host. Other windows
keep the generic visibility checks. The worker count still comes from the live Vector
core count, and the staging capacity remains bounded by the existing 16,384-element
workspace limit.

Using the same 3-warmup, 1 GiB cache-flush, 15-window FFTS protocol, a direct
full-window kernel run for `S_kv=14336, K=1792` measured `17.7386 us` mean DeviceTime
with one FFTS kernel per window. Relative to the previous strict-scaled public
baseline of `22.0708 us`, this is `1.244x`, below the `18.3923 us` threshold for a
1.2x improvement. The corresponding public-wrapper run measured `19.1713 us` on the
same development board. These numbers are sensitive to board contention, so the
17.7386 us result should be repeated on the reserved 950DT_9582 acceptance card. A
later direct repeat on the unreserved board reached `22.836 us`, so this development
card does not establish a stable acceptance number by itself.

The resident SIMD kernel remains available for short rows and multi-row cases. The long single-row decode routing condition is shape-based and does not hard-code the NPU core count. These are development measurements on the 28-core `9572` board. Formal 32-core acceptance still requires the target `9582` device with the configured clock lock and reservation.
