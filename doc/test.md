# 测试 flow 示例


## 测试步骤：

1. 量化-kuiloong-quant
2. 编译-kuiloong-mlir
3. 后端-kuiloong-NN
4. 仿真-kuiloong-sim

## 测试命令（以MLPerf ad01为例）

当前量化切分步骤（kuiloong-quant）尚有内容未合并，请参考下面从mlir开始的内容
切分好的模型放在 kuiloong-mlir/model/ad01_slice_output_32KB

### kuiloong-mlir
cd 到 kuiloong-mlir 下，执行：
```
bash compile_batch.sh model/ad01_slice_output_32KB/ ad01
```

编译结果存放在 kuiloong-mlir/test/ad01
要将结果目录复制到后端10_modeltest case目录下，重命名为nn2，替换生成的user code：
```
cp -r kuiloong-mlir/test/ad01 kuiloong-NN/test/software/lkssfull/tests/10_modeltest/nn2
```
```
cp kuiloong-NN/test/software/lkssfull/tests/10_modeltest/nn2/main_graph.cpp kuiloong-NN/test/software/lkssfull/tests/10_modeltest/main_graph.cpp
```
``` 
cp kuiloong-NN/test/software/lkssfull/tests/10_modeltest/nn2/main.cpp kuiloong-NN/test/software/lkssfull/tests/10_modeltest/main.cpp 
```

### kuiloong-NN
cd 到 kuiloong-NN/test/software/lkssfull 下，执行：
```
python3 scripts/change_object_prefix.py tests/10_modeltest/nn2/
bash my_testcase.sh lkss 10_modeltest
```

后端结果存放在 kuiloong-NN/test/testcase/lkss/10_modeltest

### kuiloong-sim
cd 到 项目根目录 ./ ，执行：
```
cp -r kuiloong-NN/test/testcase/lkss/10_modeltest/* kuiloong-sim/firmware/10_modeltest/
 
sh scripts/sim/run_pp.sh case 10_modeltest
```

运行完看到结果：
```
=== 模式: 运行指定案例 ===
--- 开始执行仿真器 ---
案例名称: 10_modeltest
进入 kuiloong-sim  目录...
Running simulation case: 10_modeltest
🐱--VEU Unit has been initialized.
🐱--VEU Unit ID is : 1
🐱--DMA Unit has been initialized.
🐱--DMA Unit ID is : 5
🐱--Connected: 1 FLASH + 3 SRAM(s)
[Running] PC: 0x1656        CNT:    1233000VEU running time:  292.5
SAU running time:  24970
CPU running time:  2466902
Total running time:  2492164.5
✓ 提取到 41 条内存操作记录
✓ 最大内存使用量: 12288 bytes (12.00 KB)
Saved: tmp/seq_0.csv
✓ 图表已保存到 tmp/ 目录
=== 所有操作完成 ===
```