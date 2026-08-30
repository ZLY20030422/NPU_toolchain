# 成员2 对齐 Conv 验收文档（p0）

## 任务

`对齐 Conv p0s1 / p0s2`

## 文件路径

`kuiloong-NN/test/software/app/operator_tasks/member2_conv_aligned_p0.cpp`

## 验收结果

| 配置 | 输出 | 结果 | REF_CYCLES | SAU_CYCLES | 更优路径 |
| --- | --- | --- | ---: | ---: | --- |
| p0s1 | 14×14 | PASS | 129,974 | 90,578 | SAU |
| p0s2 | 7×7 | PASS | 33,878 | 56,742 | CPU |

## 结论

1. 在 padding=0 场景下，stride=1 时 SAU 更优。
2. 在 padding=0 场景下，stride=2 时 CPU 更优。
3. 路径选择不是固定的，要按具体尺寸比较拍数。

## 对齐尺寸

这组 case 本身已经是对齐输入，不需要额外补零到 16 倍数。

## 记录要求

要同时记录输出尺寸和拍数，不然只写 PASS 会失真。
