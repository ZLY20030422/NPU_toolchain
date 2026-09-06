# DW、PW、Softmax、Padding 完整实现与验收

## 1. 完成结论

图片要求的 9.1–9.7 已形成代码、指令配置核对、参考模型、参数化测试和 Docker 指令级仿真的
完整闭环：

- DW：3×3 depthwise convolution，紧凑权重 `[C][3][3]`，运行前按硬件要求复制成
  `(3×3) × (OC×us)`，其中 `OC=C`、`us=16`；
- PW：把输入看成 `C × (H×W)`，权重严格使用 `C × OC` 布局；
- DW/PW 均覆盖 stride=1/2、padding=0/1；
- Softmax：先减行最大值，再查 256 项指数 LUT，最后归一化为 q0.7 `[0,127]`；
- Padding：提供四边独立 padding 和自定义填充值的通用 NCHW 接口，同时保留 SAU 所需的
  16-byte pitch/尾部补零接口；
- RISC-V 固件编译通过，Kuiloong 指令级仿真 10/10 通过，最终标记为
  `DW_PW_SOFTMAX_PADDING_FINAL PASS`。

## 2. 代码入口

| 内容 | 文件 | 关键接口 |
|---|---|---|
| DW | `kuiloong-NN/acenn/matrix/convdw.hpp` | `Dwconv`、`DwconvPackedKernel` |
| PW | `kuiloong-NN/acenn/matrix/convpw.hpp` | `Pwconv2d`、`Pwconv`、`PwconvScalar2d` |
| Softmax | `kuiloong-NN/acenn/matrix/softmax_v.hpp` | `Softmax8_out_runtime` |
| Padding | `kuiloong-NN/acenn/matrix/padding.hpp` | `Padding2d`、`Padding2dAlloc`、`PaddingTile` |
| 运行时路由 | `kuiloong-NN/acenn/wrapper/npu_wapper_if.cpp` | `Kui_Conv`、`Kui_Softmax` |
| 固件验收 | `kuiloong-NN/test/software/app/operator_tasks/dw_pw_softmax_padding_suite.cpp` | 10 个场景 |

## 3. DW 通用算子

输入、权重、输出均为紧凑 NCHW/CHW：

```text
input  [C,H,W]
kernel [C,3,3]
bias   [C] (可选，INT16)
output [C,OH,OW]
OH = floor((H + 2P - 3) / S) + 1
OW = floor((W + 2P - 3) / S) + 1
```

`DwconvReplicateKernelByVeu` 将每个 `(channel,tap)` 标量复制 `us=16` 次，最终布局为
`[9][tile_C][16]`，即任务提示中的 `(3×3) × (OC×us)`。DW 的 SAU 配置采用
`register_mode=2`、`conv_kernel=3`；通道数按最多 32 分 tile，高度按 2 行输出分 tile，避免
一次申请完整 im2col。

旧代码对 p0s2 使用了特殊输出尺寸，16×16 会错误得到 8×8。本版本删除该特例，统一使用标准
卷积公式，所以 p0s2 的 16×16 输入正确得到 7×7。非 16 对齐行由 `PaddingTile` 逐行清零并
补齐，不会把下一行数据泄漏进当前卷积窗口。

## 4. PW 通用算子

PW 严格按图片提示解释为矩阵乘：

```text
feature: C × (H×W)
kernel : C × OC
output : OC × (OH×OW)
```

`p0s1` 走 SAU 原生 PW 模式（`conv_kernel=1`）；`p0s2` 抽取 stride=2 的空间点后走
16×16 SAU GEMM tile；padding 非零时走完整语义路径，因为边界输出只含 bias，不能简单复用
无 padding 的地址发生器。所有路径都执行 INT32 累加、算术右移 `cutbit`、INT8 饱和，并保持
相同的 `C×OC` 权重布局。

公开入口 `Pwconv2d` 接收 `pad_H/pad_W`，旧 `Pwconv` ABI 作为 p0 兼容入口保留。wrapper 已改为
把模型的 padding 参数传给 `Pwconv2d`，不再静默丢弃 1×1 卷积的 padding。

## 5. Softmax 与 Padding

Softmax 每行执行：

```text
max = max(x)
shifted = clamp((x-max) << diff_scale_shift, -255, 0)
exp_q = LUT[shifted + 255]
out = round(exp_q × 127 / sum(exp_q))
```

输入为 INT8 logits，输出为 q0.7 INT8 概率 `[0,127]`。另有 acc16/acc32 入口负责
`floor(acc / 2^input_div_shift)` 和裁剪。测试覆盖极值 `-128/127`、等值行、单调性和归一化；
由于每个元素独立取整，整数行和允许在 127 附近有少量误差。

`Padding2d` 支持 `(top,bottom,left,right)` 四个独立参数与任意 INT8 填充值，输出保持紧凑
NCHW。`PaddingTile` 是硬件 staging 接口，额外处理 128-bit 总线 pitch、逻辑 padding 和物理
尾部补零；两者职责分离。

## 6. 与仿真器 SAU 配置逐字段核对

ACENN 的 `ins1..ins8` 与 `kuiloong-sim/src/SAU/SAU.py` 的解析一致：

| 字段 | ACENN 编码 | 仿真器解析 | DW/PW 值 |
|---|---|---|---|
| `register_mode` | `ins1[1:0]` | `ins1_lsb & 0x03` | DW=2，PW=0 |
| `conv_kernel` | `ins1[3:2]` | `(ins1_lsb >> 2) & 0x03` | DW=3，PW=1 |
| `stride` | `ins1[4]` | `(ins1_lsb >> 4) & 1` | stride-1，即 0/1 |
| `shift_mode` | `ins1[5]` | `(ins1_lsb >> 5) & 1` | INT8=0 |
| `transpose_mode` | `ins2[1:0]` | `ins1_msb & 0x03` | 0 |
| `cutbit` | `ins2[6:2]` | `(ins1_msb >> 2) & 0x1f` | 0–31 |
| B/A/D xstep | `ins3` 的 7-bit 字段 | `ins2_lsb` 对应字段 | 由 pitch/16 计算 |
| B/A/D chstep | `ins4` 的 8-bit 字段 | `ins2_msb` 对应字段 | 由布局计算 |
| A/B 地址 | `ins5/ins6[19:0]` | 加 SRAM base `0x20000000` | 20-bit offset |
| start/id/D 地址 | `ins7` | `ins4_lsb` | start=1 |
| bias/work/flow/times | `ins8` | `ins4_msb` | bias 决定 work_mode |

仿真器在 `conv_kernel>1 && register_mode==2` 时进入 DW burst/mask 路径；在
`conv_kernel==1` 时进入 PW 路径。stride 解码后以 `stride+1` 参与地址更新，与 ACENN 写入的
`Stride-1` 完全对应。本次实际仿真同时跑通 p0s1 与 p0s2 的硬件路径，证明编码和解码一致。

## 7. 验收结果

| # | 算子 | 参数 | 输出 | 周期 | 结果 |
|---:|---|---|---|---:|---|
| 1 | Padding | T/B/L/R=1/2/2/1 | 5×6 | - | PASS |
| 2 | DW | p0s1 | 5×7 | 80,660 | PASS |
| 3 | PW | p0s1 | 5×7 | 74,528 | PASS |
| 4 | DW | p0s2 | 3×4 | 79,762 | PASS |
| 5 | PW | p0s2 | 3×4 | 65,348 | PASS |
| 6 | DW | p1s1 | 7×9 | 88,190 | PASS |
| 7 | PW | p1s1 | 7×9 | 284,110 | PASS |
| 8 | DW | p1s2 | 4×5 | 80,152 | PASS |
| 9 | PW | p1s2 | 4×5 | 73,146 | PASS |
| 10 | Softmax | M=2,N=5 | row sums 128/125 | - | PASS |

所有场景 `mismatches=0`。整段仿真统计：VEU 486 cycles、SAU 1,754 cycles、CPU
1,166,672 cycles、总计 1,168,912 cycles。表中算子周期包含调用、数据准备和等待 idle 的开销。

## 8. 复现命令

Docker 固件与指令级仿真：

```bash
source /tools/env.sh
make -C kuiloong-sim build
make -C kuiloong-NN/test/software/app sim \
  TASK_SOURCE=operator_tasks/dw_pw_softmax_padding_suite.cpp
mkdir -p kuiloong-sim/firmware/gcc_backend kuiloong-sim/log
cp kuiloong-NN/test/software/app/build/{firmware.txt,instruction.hex,memory.hex} \
  kuiloong-sim/firmware/gcc_backend/
cd kuiloong-sim
python3 -B main_config.py --case gcc_backend
```

原始日志保存于 `test_results/dw_pw_softmax_padding/`：`app_build.log`、
`simulator_stdout.log`、`gcc_backend.log`。
