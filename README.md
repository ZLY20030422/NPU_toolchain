# NPU_toolchain 算子任务记录

这个仓库是我这次做 NPU 算子任务用的。先说明一下，我现在是刚升大三，之前基本没有接触过
NPU 工具链，刚开始看到 RISC-V、VEU、SAU、pitch 这些东西时其实比较懵。现在也不能说把整个
项目都弄懂了，只是沿着“测试程序 -> 编译成固件 -> Python 仿真器运行 -> 看 UART 日志”这条线，
把这次要求的算子跑通了。

这次不是五个人各做一小块。最后的要求是每个人都要有完整版本，所以我自己的分支里也包含全部：

- MatMul 三组：16×16×16、32×64×32、64×256×256
- Conv 八组：W=16 和 W=10，各自把 padding=0/1、stride=1/2 都跑一遍

统一入口在：

`kuiloong-NN/test/software/app/operator_tasks/full_operator_suite.cpp`

它会一次按顺序跑完 11 个用例，不用再手工换 member1、member2 那些 cpp。旧的 member 文件我
没有删，主要是留着看以前怎么分开排错，但不能再把它们当作最终分工。

## 我目前对这个项目的理解

我理解得可能还比较浅。CPU 这边先准备输入和参考答案，ACENN 里的 GEMM/Conv2D 再配置 SAU
去计算。`msetins1` 到 `msetins4` 不是普通的 C++ 函数，它们最后对应自定义指令，主要把模式、
尺寸和 A/B/D 地址等信息告诉 SAU。算完以后软件会等 busy 清零，再把输出和参考结果逐元素比较。

MatMul 最开始有一个让我很困惑的地方：旧实现按 8 路小块运行，但现在仿真配置是 16×16 SAU，
组合起来会一直 busy。所以最终走的是 `gemm.hpp` 里面当前能正常工作的 16-lane tiled GEMM。

卷积里我觉得最容易出错的是 W=10。它一行只有 10 个 int8，但数据通路一拍是 16 byte。如果直接
连续读，下一行的数据可能混进上一行结尾。现在的处理是每行按 16 byte pitch 放，后面 6 byte 补
零，算完再把输出压紧。padding=1 的边界零和这 6 个物理补零不是完全一回事，这一点我排错之后
才比较清楚。

stride=2 也改过一次。3×3、输入 16、padding=0 时，输出应该是：

`floor((16 - 3) / 2) + 1 = 7`

原来代码里有按 8 算的特殊情况，已经去掉了。

## 我实际怎么跑的

我是用 Docker 里的 Linux 工具链跑的，镜像是 `npu_toolchain:latest`。大概命令如下（仓库要先
挂载到容器的 `/workdir/gitee_toolchain`）：

```bash
source /tools/env.sh
make -C kuiloong-sim clean
make -C kuiloong-sim build

make -C kuiloong-NN/test/software/app clean
make -C kuiloong-NN/test/software/app sim \
  TASK_SOURCE=operator_tasks/full_operator_suite.cpp

cp kuiloong-NN/test/software/app/build/{firmware.txt,instruction.hex,memory.hex} \
  kuiloong-sim/firmware/gcc_backend/

cd kuiloong-sim
python3 -B main_config.py --case gcc_backend
```

这次不是只看编译有没有报错。完整仿真日志里有 11 行结果，每行都是 `PASS mismatches=0`，最后是：

```text
OPERATOR_TASK_FINAL PASS
```

原始日志都放在 `test_results/full_suite/`。我觉得最直接应该先看
`test_results/full_suite/gcc_backend.log`，里面能看到每个尺寸、padding、stride、REF_CYCLES、
SAU_CYCLES 和 mismatch。`simulator_stdout.log` 是整段仿真的 CPU/VEU/SAU 总周期。

更完整的结果表和实现说明在根目录的：

- `完整算子实现与Docker验收报告.md`
- `项目架构_指令配置与完整Docker验收.md`

## 还有一些没有完全弄明白的地方

目前我能沿着代码定位 msetins 的配置，也大致能理解 tile、flow 和 SRAM 地址，但还不能只看一组
指令字就马上在脑子里还原全部数据流。DMA 代码仓库里是有的，不过这次手写算子测试主要在 SRAM
里准备数据，并不是把 DMA 当成测试的关键路径，所以我没有为了“看起来内容多”强行把 DMA 加进来。

另外 `REF_CYCLES` 是固件里生成参考答案的周期，`SAU_CYCLES` 也包括调用和准备的开销，它们不能
直接当成最终芯片性能。我现在主要拿这些数确认同一个测试能复现、修改前后有没有明显异常。

如果后面继续做，我想先把一个 16×16 GEMM tile 的 msetins 配置逐字段抄出来，对照仿真器里的
CSR 解析走一遍。这样应该比只看最终 PASS 更能理解这个架构。现在这个版本至少把课程要求的 11
个用例、非对齐处理、周期记录和 Docker 复现都留全了。

