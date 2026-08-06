
# make CASE_NAME=func
# make CASE_NAME=demo

# 默认LLVM IR文件名
CASE_NAME ?= func

default: so

so:gen_runtime_lib gen_ir_lib

gen_runtime_lib:
	gcc -shared -fPIC -o runtime.so $(CASE_NAME)/runtime.c

gen_ir_lib:
	clang -shared ../$(CASE_NAME).ll -o kuiloong.so
