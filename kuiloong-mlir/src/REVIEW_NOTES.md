# Kuiloong Compiler Review Notes

本文档记录 `src/kuiloong.cpp` 编译器入口及核心 lowering 路径的 review 结论。

## Current Path

`compile_batch.sh` 对每个 slice 调用：

```bash
./build/kuiloong "$py_file" -emit=llvm
```

真实路径：

```text
sliceN.py
  -> parseInputFile
  -> LexerBuffer + Parser::parseModule
  -> mlirGen(AST)
  -> createLowerToAffinePass
  -> createLowerToLLVMPass
  -> translateModuleToLLVMIR
  -> sliceN.ll
```

关键模块：

- `src/kuiloong.cpp`：命令行入口、输入类型推断、pass pipeline、LLVM IR 导出。
- `include/Frontend/Parser.h`：KuiLoong DSL parser；文件顶部全局 `var` 会被解析为伪函数 `global_var`。
- `src/Dialect/KuiLoong/MLIRGen.cpp`：AST 到 KuiLoong dialect MLIR。
- `src/Pass/Conversion/LowerToAffineLoops.cpp`：`kuiloong.func/call/return` 到 `func.func/call/return`，tensor 类型仍保留。
- `src/Pass/Conversion/LowerToLLVM.cpp`：tensor 类型转 opaque pointer，global constant 转 LLVM global，runtime call 转 LLVM call。

## `--32bit` Semantics

`--32bit` 已收束为兼容选项：

- 只控制未显式返回类型的 generic `kuiloong.call` 默认结果类型。
- 不带 `--32bit`：generic call 默认返回 `i64`。
- 带 `--32bit`：generic call 默认返回 `i32`。
- 它不选择 LLVM target，也不改变 `dumpLLVMIR()` 的 target triple/data layout。
- 正常模型中的 `Kui_*` 调用由 `MLIRGen.cpp` 显式生成 `tensor<*x...>` 返回类型，因此现有 slice 路径有无 `--32bit` 的 MLIR/LLVM 产物应保持一致。

已验证：

- 真实 `slice1.py` 有无 `--32bit`：
  - `-emit=mlir` 输出一致。
  - `-emit=llvm` 输出一致。
  - LLVM target 仍为 host triple：`x86_64-unknown-linux-gnu`。
- 最小 generic call：
  - `Foo()` 不带 `--32bit` 生成 `kuiloong.call @Foo() : () -> i64`。
  - `Foo()` 带 `--32bit` 生成 `kuiloong.call @Foo() : () -> i32`。

## Open Risks

- LLVM IR 当前仍使用 host target triple/data layout；真正 riscv32 object 由后续 `clang -target riscv32` 处理。
- 如果未来希望 `kuiloong` 直接生成 riscv32-targeted LLVM IR，需要新增明确 target 选项，而不是复用当前 `--32bit` 兼容语义。
- `Kui_*` runtime ABI 主要依赖 tensor 到 pointer 的 lowering 和 `func.call` 声明签名，后续 review 应重点检查 `LowerToLLVM.cpp` 的 pointer 化与 NN runtime 原型是否完全一致。

## Runtime ABI Review

当前主路径：

```text
sliceN.py
  -> KuiLoongCallOp(Kui_*)
  -> LowerToAffine: func.call，仍保留 tensor 类型
  -> LowerToLLVM: tensor<i8/i16/f32> -> ptr，标量 int -> i32
  -> clang -target riscv32
  -> lkssfull Makefile 链接 nn2/*.o + acenn/wrapper/*.cpp
```

结论：

- `LowerToLLVM.cpp` 的 ABI 模型是“tensor 全部 pointer 化，标量保持 `i32`”。这与 `acenn/wrapper` 当前主实现中的 `int8_t*`、`int16_t*`、`int32_t` 参数模型一致。
- `lkssfull/Makefile` 会编译 `../../../acenn/wrapper/*.cpp`，因此当前 batch 主链路实际使用的是：
  - `kuiloong-NN/acenn/wrapper/npu_wapper_if.cpp`
  - `kuiloong-NN/acenn/wrapper/conv_specialized.cpp`
- `mnist_0519_16K` smoke 生成的 LLVM IR 中，以下符号已在 `acenn/wrapper` 找到匹配实现：
  - `Kui_Conv_2D`
  - `Kui_Conv_PW2D`
  - `Kui_Conv_NoFree`
  - `Kui_Add_NCHW`
  - `Kui_GlobalAveragePool`
  - `Kui_Flatten`
  - `Kui_Relu`
  - `Kui_Gemm`
- `firmware.map` 已显示 `conv_specialized.o` 与 `npu_wapper_if.o` 被链接，且能解析 `Kui_Conv_2D`、`Kui_Add_NCHW`、`Kui_GlobalAveragePool` 等符号。

需要保持警惕：

- `kuiloong-NN/test/software/lkss/npu_wapper_if.cpp` 和 `kuiloong-NN/test/software/runtime/npu_wapper_if.cpp` 是旧 wrapper，签名和符号覆盖面落后于当前 `extra_re/code_generator` 生成的 ABI。例如旧 `Kui_Relu` 只有 3 个参数，而当前生成路径会调用 5 参数版本。
- `compile_file.sh` 仍是单文件 legacy/demo 入口，继续使用 `extra.py + generate_main.py`。如果它的产物拿去链接旧 wrapper，可能出现缺符号或参数 ABI 不一致；后续应考虑标记为 legacy，或改到与 `compile_batch.sh` 同一套 `extra_re + acenn/wrapper` ABI。

## Tensor Conversion Path

tensor 在编译链里的角色是“前中端类型载体”，到 LLVM IR 后会被压成 runtime ABI 的裸指针：

```text
DSL / sliceN.py
  -> MLIRGen: kuiloong tensor
  -> LowerToAffine: func + tensor
  -> LowerToLLVM: llvm ptr
  -> LLVM IR: ptr + i32 shape/value args
  -> acenn/wrapper: int8_t*/int16_t* + int32_t
```

分阶段看：

1. `MLIRGen.cpp`
   - 全局权重/常量数组生成 `kuiloong.global_constant`，值保存在 `DenseElementsAttr` 里，类型是 `tensor<...xi8/i16/f32>`。
   - 函数中引用全局数组时生成 `kuiloong.get_global_constant`，结果类型通常是 `tensor<*xi8/i16/f32>`。
   - `Kui_*` 调用生成 `kuiloong.call`，返回类型显式设成 `tensor<*xelem>`；`elem` 默认跟第一个 tensor 输入一致，常见是 `i8`。
   - shape 不靠 tensor 类型完整传递给 runtime，而是由 Onnxgraph/CodeGen 在 DSL 调用参数中显式生成一串整数，比如 `N,C,H,W,kernel_H,...`。

2. `LowerToAffineLoops.cpp`
   - `kuiloong.func` 变成 `func.func`，函数签名里的 tensor 类型保持不变。
   - `kuiloong.call` 变成 `func.call`，必要时插入 `func.func private` 声明，参数和返回仍然是 tensor。
   - `kuiloong.global_constant` 和 `kuiloong.get_global_constant` 在这一层保留，等待 LLVM lowering 处理。

3. `LowerToLLVM.cpp`
   - 自定义 `LLVMTypeConverter` 将 `RankedTensorType/UnrankedTensorType<i8/i16/f32>` 全部转换为 `!llvm.ptr`。
   - `func.func`、`func.call` 通过标准 `FuncToLLVM` pattern 改写成 LLVM 函数/调用；因此 `tensor<*xi8>` 返回会变成 `ptr` 返回。
   - `kuiloong.global_constant` 降成 `llvm.global`：例如 `tensor<160xi8>` 变成 `[160 x i8]` 常量全局。
   - `kuiloong.get_global_constant` 降成全局地址，最终也是 opaque `ptr`。

4. LLVM IR / runtime ABI
   - tensor 类型信息消失，只剩 `ptr`、`i32` 等 LLVM 类型。
   - 例如：

```llvm
declare ptr @Kui_Conv_2D(ptr, i32, i32, i32, i32,
                         ptr, i32, i32, i32, i32,
                         ptr, i32, i32, i32, i32,
                         ptr, i32)
```

   - wrapper 侧依赖参数位置恢复语义：`ptr` 在 C++ 中分别解释成 `int8_t* input/kernel`、`int16_t* bias/scale`，shape/stride/pad 等由相邻 `i32` 参数提供。

关键约束：

- LLVM opaque pointer 下不再区分 `int8_t*` 和 `int16_t*`，所以 ABI 正确性主要靠生成器的参数顺序和 wrapper 函数签名保持一致。
- tensor 的 rank/shape 不会自动进入 runtime；需要在 `Kui_*` 调用参数中显式携带。
- 当前 converter 只支持 `i8/i16/f32` tensor，新增元素类型需要同时扩展 `MLIRGen`、`LowerToLLVM` 和 wrapper ABI。

设计意图：

- 这套方案的核心是把“类型语义”和“运行时 ABI”分层处理：前中端用 tensor 表达算子输入输出的数据语义，后端边界再统一下沉成硬件/runtime 能消费的指针 ABI。
- shape 不依赖 tensor 类型一路保真到 runtime，而是在生成 DSL 调用时显式固化成参数。这让 LLVM lowering 可以保持简单，也让 wrapper 侧直接拿到硬件算子需要的维度信息。
- 因此这里解决的不是通用 tensor memory model lowering，而是面向当前 `Kui_*` runtime 的专用下沉：`tensor` 负责承载编译期语义，`ptr + i32` 负责承载运行期 ABI。

## Shape Lowering Decision

这里的核心取舍是：尺寸信息到底“编进代码”，还是“随数据流动”。

两条通用路线：

- 静态尺寸：尺寸保留在 `tensor<MxNxi8>` / `memref<MxNxi8>` 类型中，lower 到 LLVM 时 fold 成常量。最终要么参与地址计算后消失，要么作为 `i32`/`i64` 立即数传给 runtime。
- 动态尺寸：走标准 bufferize/memref lowering，尺寸进入 memref descriptor。descriptor 通常包含 allocated pointer、aligned pointer、offset、sizes、strides。

当前 Kuiloong 主链路选择的是第一类静态尺寸方案的专用 ABI 形态：

```text
bare pointer + 手动展开的 i32 shape/value 参数
```

需要注意，当前实现里 shape 展开发生得比较早：

```text
Onnxgraph/CodeGen
  -> 生成 Kui_* DSL 调用时写入 N,C,H,W,kernel_H,... 等整数参数
  -> MLIRGen 将这些整数生成为 i32 常量
  -> LowerToLLVM 只负责 tensor -> ptr，以及 func.call -> llvm.call
```

因此现在并不是从 `memref` descriptor 中抽取 size，也没有依赖标准 `memref-to-llvm` 的 descriptor ABI。最终 LLVM IR 会直接长成：

```llvm
call ptr @Kui_Conv_2D(ptr %input,
                      i32 1, i32 16, i32 16, i32 16,
                      ptr @weight,
                      i32 16, i32 16, i32 3, i32 3,
                      ptr @bias,
                      i32 16, i32 1, i32 1, i32 1,
                      ptr @scale,
                      i32 1)
```

这条路线适合当前硬件算子库：

- 避开 memref descriptor 的 C ABI 对接问题。
- 静态尺寸在 IR 中是常量，runtime 无需解析 shape 结构。
- wrapper 签名稳定，由 `extern "C"` 的 `int8_t*/int16_t* + int32_t` 参数序列定义 ABI。

如果未来引入真正动态 shape，不能继续假设 shape 都由 CodeGen 常量化；届时有两种选择：

- 继续保持扁平 C ABI：在自定义 lowering pattern 中显式把动态 size 展开为 `i32` 操作数传给 wrapper。
- 改用 descriptor ABI：需要引入稳定的 C wrapper，例如 `_mlir_ciface_*` 或自定义 struct，不能直接让现有 `int8_t* + int32_t` wrapper 接 MLIR descriptor。

`i32` shape 参数也是有意选择：MLIR/memref 标准 sizes 常见是 `i64`，但当前 NPU SRAM tile 尺寸远小于 `i32` 上限，用 `i32` 更贴近 wrapper 和硬件寄存器接口。如果未来中间路径产生 `i64` size，需要在 ABI 边界显式截断或校验。
