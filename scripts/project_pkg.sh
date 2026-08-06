#!/bin/bash

clear_project() {
  echo "--- 开始清理项目 ---"
  rm -rf kuiloong-mlir
  rm -rf kuiloong-quant
  rm -rf kuiloong-NN
  rm -rf kuiloong-sim
  echo "--- 清理完成 ---"
}

clone_project() {
  echo "--- 开始克隆仓库 ---"
  git clone git@10.0.0.17:lyt/kuiloong-mlir.git
  git clone git@10.0.0.17:npu/kuiloong-quant.git
  git clone git@10.0.0.17:npu/lpnpu_sim.git
  git clone git@10.0.0.17:npu/kuiloongnn.git
  echo "--- 克隆完成 ---"
}

rename_project() {
  echo "--- 开始重命名仓库 ---"
  mv kuiloong-mlir kuiloong-mlir
  mv kuiloong-quant kuiloong-quant
  mv kuiloongnn kuiloong-NN
  mv lpnpu_sim kuiloong-sim
  echo "--- 处理完成 ---"
}

checkout_project() {
  echo "--- 开始切换分支 ---"
  cd kuiloong-mlir && git checkout globaltestnow && rm -rf .git && cd ..
  cd kuiloong-quant && git checkout master && rm -rf .git && cd ..
  cd kuiloong-NN && git checkout mikui_mpw && rm -rf .git && cd ..
  cd kuiloong-sim && git checkout master && rm -rf .git && cd ..
  echo "--- 切换完成 ---"
}

clean_noron() {
  echo "--- 开始清理内容 ---"
  # 删除IDE和构建相关目录
  rm -rf .idea
  rm -rf .vscode
  rm -rf testcase
  echo "--- 处理完成 ---"
}

echo "---------------------------- 开始清理项目... ----------------------------"
clear_project
clone_project
rename_project
checkout_project
clean_noron
echo "---------------------------- 项目清理完成！----------------------------"
