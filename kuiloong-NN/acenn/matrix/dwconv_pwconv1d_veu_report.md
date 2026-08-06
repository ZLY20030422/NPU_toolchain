# DWConv 与 1D PWConv(VEU) 实现说明

## 1. DWConv 运算与指令配置方式

参考实现位于 [conv1d.hpp](conv1d.hpp) 中的 `DepthwiseConv1d_vmac`。

### 1.1 运算定义

Depthwise 1D 卷积（每个通道独立）:

- 输入布局: `[channels][in_L]`
- 卷积核布局: `[channels][kernel_L]`
- 输出布局: `[channels][out_L]`
- 输出长度: `out_L = (in_L + 2*padding - kernel_L) / stride + 1`

每个输出点:

`out[c][ol] = sum_{k=0..kernel_L-1}(in_pad[c][ol*stride+k] * ker[c][k])`

随后进行:

1. `>> cutbit`
2. 饱和到 `[-128, 127]`

### 1.2 VEU 指令配置

DWConv 的 VEU 配置流程:

1. 设置全局工作模式 `VEUCFG`
   - `MODE(CFG_I8)`
   - `WRITE_BACK(1)`
   - `CLEAR_OB(1)`
2. 设置向量长度 `VEUVLEN = 8 * K_pad`
   - `K_pad = ceil(kernel_L/16)*16`
3. 设置掩码 `VEUMASK = 0xFFFFFFFF`
4. 每个输出点执行:
   - `vmul(win_buf, ker_aligned)` 写入 `temp_mac`
   - `vredsum(temp_mac)` 写入 `temp_scalar[0]`

说明:

- `win_buf` 是当前滑窗数据，长度 `K_pad`，尾部补零。
- `ker_aligned` 对每通道卷积核按 16 对齐补零。
- 这种方式避免大 `im2col`，只保留复用窗口 buffer。

### 1.3 DWConv 循环结构

循环顺序:

1. 外层: `c` 遍历通道
2. 内层: `ol` 遍历输出位置
3. 每次内层发射 2 条向量指令 (`vmul` + `vredsum`)

这样设计的原因:

- 通道内连续访问，缓存命中更稳定。
- 核权重 `ker_aligned[c]` 可在 `ol` 循环复用。
- 临时 buffer 固定大小，内存峰值可控。

## 2. 新增 1D PWConv 算子实现

新增函数: `PointwiseConv1d_vmac`，位置见 [conv1d.hpp](conv1d.hpp)。

函数原型:

```cpp
int8_t *PointwiseConv1d_vmac(int8_t *input, int8_t *kernel, int16_t *bias,
                             int32_t out_C, int32_t in_C, int32_t in_L,
                             int16_t cutbit)
```

输入输出定义:

- 输入: `[in_C][in_L]`
- 权重: `[out_C][in_C]`
- 输出: `[out_C][in_L]`

每个输出点:

`out[oc][ol] = sum_{ic=0..in_C-1}(input[ic][ol] * kernel[oc][ic]) + bias[oc]`

再执行 `>> cutbit` 与 int8 饱和。

## 3. 1D PWConv 的 VEU 指令与内存策略

### 3.1 指令集使用

实现只使用 VEU 相关流程:

1. `__kuiloong_ace_vsetcsr(..., VEUCFG)`
2. `__kuiloong_ace_vsetcsr(..., VEUVLEN)`
3. `__kuiloong_ace_vsetcsr(..., VEUMASK)`
4. `__kuiloong_ace_vmul(x_buf, ker_row)`
5. `__kuiloong_ace_vredsum(temp_mac)`
6. `__kuiloong_ace_vgetcsr(VEUSTATUS)` 等待硬件空闲

### 3.2 内存申请与释放

申请对象:

- `ker_aligned[out_C][K_pad]`
- `output[out_C][in_L]`
- 双路输入窗口: `x_buf0[K_pad]`, `x_buf1[K_pad]`
- 双路乘积中间结果: `temp_mac0[K_pad]`, `temp_mac1[K_pad]`
- 双路归约结果: `sum_buf0[16]`, `sum_buf1[16]`

释放策略:

- 任一申请失败时，按已申请对象逐一释放后返回 `NULL`。
- 主流程结束后按逆序释放全部临时 buffer。
- `output` 作为返回值，不在函数内释放。

## 4. 循环展开说明（重点）

### 4.1 展开维度选择

`PointwiseConv1d_vmac` 在 `ol`（序列位置）维度做 2 路展开:

- 原始: 每次迭代计算 1 个位置 `ol`
- 展开后: 每次迭代计算 `ol` 与 `ol+1`

对应代码结构:

- 主循环: `for (; ol + 1 < in_L; ol += 2)`
- 尾部处理: `if (ol < in_L)`

### 4.2 为什么按 `ol` 展开

原因:

1. 同一 `oc` 的 kernel 行可复用，不必切换权重地址。
2. 两个位置共享相同控制流，减少分支和循环维护开销。
3. 与 1D 序列访问模式一致，访存模式简单且稳定。

### 4.3 展开后计算流程

对每个 `oc`:

1. 读取 `kernel[oc]` 到 `ker_addr`
2. 填充两路输入向量:
   - `x_buf0[ic] = input[ic][ol]`
   - `x_buf1[ic] = input[ic][ol+1]`
3. 路0执行 `vmul + vredsum`
4. 路1执行 `vmul + vredsum`
5. 两路结果分别做 `bias`、`cutbit`、饱和后写回
6. 处理剩余尾元素（奇数长度）

注意:

- 当前硬件接口串行发射两路，不做并发提交。
- 即使串行，2 路展开仍减少外层循环控制成本。

## 5. wrapper 路由变更

已在 [npu_wapper_if.cpp](../wrapper/npu_wapper_if.cpp) 增加 1D 识别分支:

- 条件: `kernel_H == 1 && kernel_W == 1 && in_H == 1`
- 行为: 调用 `PointwiseConv1d_vmac`
- 其余 2D `1x1` 路径保持使用原 `Pwconv`

这样可以:

- 不影响已有 2D 模型路径
- 让 1D 点卷积路径满足 VEU 指令集要求

## 6. 风险与建议

1. 当前 `vredsum` 的读取沿用了现有工程模式（读取 `sum_buf[0]`），若硬件返回格式变化，需要同步调整读取位宽与偏移。
2. 若后续需要更高吞吐，可以继续在 `oc` 维度做双路展开（`oc` x `ol` 二维展开），但会增加临时 buffer 和调度复杂度。
3. 建议补一个最小单测：随机输入下比对标量实现与 `PointwiseConv1d_vmac` 输出一致性。
