# 仿真器执行脚本使用说明

## run_pp.sh

测试算子库案例的执行脚本，支持三种运行模式。

### 用法

```bash
bash scripts/sim/run_pp.sh <模式> [参数]
```

### 模式说明

#### 1. sample - 运行默认示例

运行默认的 gcc_backend 示例案例。

```bash
bash scripts/sim/run_pp.sh sample
```

#### 2. case - 运行指定案例

运行指定名称的单个测试案例。

```bash
bash scripts/sim/run_pp.sh case <案例名>
```

**示例：**
```bash
bash scripts/sim/run_pp.sh case gcc_backend
bash scripts/sim/run_pp.sh case 7_sau_KUILOONG_DEBUG_TEST_GEMM
```

#### 3. batch - 运行批量测试

批量运行预定义的测试案例列表，日志会保存到 `kuiloong-sim/log/batch/` 目录。

```bash
bash scripts/sim/run_pp.sh batch
```

**批量测试包含的案例：**
- 7_sau_KUILOONG_DEBUG_TEST_GEMM
- 7_sau_KUILOONG_DEBUG_TEST_FC
- 7_sau_KUILOONG_DEBUG_TEST_PWCONV
- 7_sau_KUILOONG_DEBUG_TEST_CONV
- 7_sau_KUILOONG_DEBUG_TEST_CONV_S2
- 7_sau_KUILOONG_DEBUG_TEST_DWCONV
- 7_sau_KUILOONG_DEBUG_TEST_DWCONV_S2
- 7_sau_KUILOONG_DEBUG_TEST_GEMM_16B
- 7_sau_KUILOONG_DEBUG_TEST_FC_16B
- 7_sau_KUILOONG_DEBUG_TEST_PWCONV_16B
- 7_sau_KUILOONG_DEBUG_TEST_CONV_16B
- 7_sau_KUILOONG_DEBUG_TEST_CONV_S2_16B
- 7_sau_KUILOONG_DEBUG_TEST_DWCONV_16B
- 7_sau_KUILOONG_DEBUG_TEST_DWCONV_S2_16B

### 输出文件

- **仿真日志**: `kuiloong-sim/log/gcc_backend.log`
- **批量日志**: `kuiloong-sim/log/batch/<案例名>_gcc_backend.log`
- **分析结果**: `kuiloong-sim/tmp/` 目录下的分析文件

### 注意事项

1. 执行前确保当前目录包含 `kuiloong-sim` 子目录
2. 批量测试会自动创建日志目录并保存每个案例的日志文件
3. 所有模式都会在执行后运行 `malloc_analysis_ff.py` 进行内存分析
