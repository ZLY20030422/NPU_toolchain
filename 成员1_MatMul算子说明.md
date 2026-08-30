# 成员 1：MatMul 算子结果与实现说明

> 历史组件说明：本文记录旧分工阶段的 MatMul 成果；最终要求为五位成员各自提交完整 11 用例。

## 任务与文件路径

- 本人分支：`codex/member1-matmul`
- 本人算子测试入口：`kuiloong-NN/test/software/app/operator_tasks/member1_matmul.cpp`
- 共用校验/计时实现：`kuiloong-NN/test/software/app/operator_tasks/operator_test_common.hpp`
- 被测 ACENN 算子：`kuiloong-NN/acenn/matrix/matmul.hpp`
- 构建入口：`kuiloong-NN/test/software/app/Makefile`

覆盖图片指定的三个矩阵规模：`16×16×16`、`32×64×32`、`64×256×256`，分别表示
`A[M,K] × B[K,N] -> D[M,N]`。

## 实现思路

输入使用固定公式生成，保证每次提交结果可复现。B 使用稀疏 0/1 数据，避免 `cutbit=0` 时
INT8 输出饱和掩盖地址或布局错误。先用 CPU 三重循环生成黄金结果，再调用 SAU 路径
`Matmul(a,b,M,K,N,0)`，等待 `kuiloong_ace_sau_wait_idle()` 后逐元素比较。

CPU 与 SAU 前后均读取 `rdcycle`，日志给出 `CPU_CYCLES`、`SAU_CYCLES`、mismatch 数量。
只有三个尺寸全部 mismatch=0 时，最终输出 `OPERATOR_TASK_FINAL PASS`。

当前 ACENN `Matmul` 的 B 为 K×N 行主序；输出为 M×N INT8。函数对 A 存在条件所有权逻辑，
测试遵循现有 ABI，不重复释放 A，防止 double-free。

## 编译与仿真

在仓库要求的 Linux 工具链容器内运行：

```bash
cd kuiloong-NN/test/software/app
make clean
make sim TASK_SOURCE=operator_tasks/member1_matmul.cpp
cd ../../../sim/simulator
make all
```

验收日志：

```text
MATMUL_RESULT M=16 K=16 N=16 ... PASS mismatches=0
MATMUL_RESULT M=32 K=64 N=32 ... PASS mismatches=0
MATMUL_RESULT M=64 K=256 N=256 ... PASS mismatches=0
OPERATOR_TASK_FINAL PASS
```

拍数必须以本次仿真日志为准，不把 C++ 主机耗时或理论 MAC 数冒充硬件拍数。若最大尺寸
分配失败，应记录 `MATMUL_ALLOC_FAIL`，再由负责人结合链接脚本调整 heap，而不能跳过该尺寸。

## 完成状态

代码已实现三个尺寸、CPU 黄金路径、SAU 路径、逐元素校验与拍数打印。本机仓库说明中记录
的预构建容器未运行，因此分支不填写伪造拍数；负责人在指定容器执行上述命令后，将原始
`gcc_backend.log` 一并提交即可形成最终实测记录。
