# 成员3 对齐 Conv 验收文档（p1）

## 任务

`对齐 Conv p1s1 / p1s2`

## 文件路径

`kuiloong-NN/test/software/app/operator_tasks/member3_conv_aligned_p1.cpp`

## 验收结果

| 配置 | 输出 | 结果 | REF_CYCLES | SAU_CYCLES | 更优路径 |
| --- | --- | --- | ---: | ---: | --- |
| p1s1 | 16×16 | PASS | 182,682 | 42,760 | SAU |
| p1s2 | 8×8 | PASS | 47,278 | 64,750 | CPU |

## 结论

1. 在 padding=1 场景下，stride=1 时 SAU 优势很明显。
2. 在 padding=1 场景下，stride=2 时 CPU 更省拍数。
3. 仍然需要按 case 选最优路径。

## 对齐尺寸

这组 case 的输入已经可直接对齐到 SAU 处理流程，不需要做额外的形状补零。

## 记录要求

验收时除了结果，还要写清楚为什么这个配置走 SAU 或 CPU。
