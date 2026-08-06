# 设置 Python 路径
export PATH=/usr/bin:$PATH

# 设置 LLVM 路径
export LLVM_HOME=/opt/llvm
export PATH=$LLVM_HOME/bin:$PATH

# 设置 riscvGCC 路径
export RISCV_HOME=/opt/riscv
export PATH=$RISCV_HOME/bin:$PATH

# 可选：显示环境变量，便于调试
echo "Python 路径: $(which python3)"
echo "LLVM 路径: $LLVM_HOME"
echo "riscvGCC 路径: $RISCV_HOME"