# lkssfull 编译和测试指南

RISC-V (rv32imc_xcvnn_zicsr) 神经网络加速器测试套件

## 快速开始

```bash
# 编译当前代码
make clean && make all

# 单个测试
bash my_testcase.sh lkssfull 4_printf

# 带宏测试
bash my_testcase.sh lkssfull 7_sau KUILOONG_DEBUG TEST_GEMM

# 批量测试
bash my_testcase.sh lkssfull testcases.txt
```

## 编译命令

```bash
make all     # 编译生成固件（firmware.elf/bin/hex）
make mod4    # 生成 mod4 格式 hex 文件
make clean   # 清理构建产物
```

**编译输出** (build/ 目录):
- firmware.elf/bin/txt/map
- instruction.hex (4KB@0x00000000)
- globala.hex (8KB@0x00004000)、globalb.hex (8KB@0x0000C000)
- flash.hex (28KB)

## 测试脚本

### 用法

```bash
bash my_testcase.sh <硬件名称> <用例名|配置文件> [宏1] [宏2]...
```

### 示例

```bash
# 单个用例
bash my_testcase.sh lkssfull 7_sau

# 带宏定义
bash my_testcase.sh lkssfull 7_sau KUILOONG_DEBUG TEST_CONV

# 批量运行
bash my_testcase.sh lkssfull testcases.txt      # 全部用例
bash my_testcase.sh lkssfull saucases.txt       # SAU 专项
```

## 可用测试用例

**tests/ 目录下的用例**:
1_norun | 2_error | 3_malloc | 4_printf | 5_builtin | 6_veu | 7_sau | 8_dma | 9_dmadecompress

**SAU 测试宏** (配合 7_sau 使用):
TEST_GEMM | TEST_FC | TEST_CONV | TEST_DWCONV | TEST_PWCONV | TEST_*_16B | TEST_*_S2

详见 testcases.txt 和 saucases.txt 配置文件

## 故障排除

```bash
# 检查编译器
which riscv32-unknown-linux-gnu-gcc

# 查看日志
cat build/fail_log.txt
cat build/elf_analysis_report.txt
```
