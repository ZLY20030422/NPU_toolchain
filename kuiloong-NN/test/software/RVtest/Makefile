CC=riscv32-unknown-linux-gnu-gcc
OBJCOPY=riscv32-unknown-linux-gnu-objcopy
OBJDUMP=riscv32-unknown-linux-gnu-objdump
PYTHON=python3
ABI=ilp32
ARCH=rv32imc_xcvnn_zicsr

SRC_DIR=.
TARGET=firmware.elf
COMMON_DIR=$(realpath ./common)
ACENN_ROOT=$(realpath ../../../acenn)

# Default: common/ provides util.h, printf.hpp, encoding.h etc.
# Override for NN model tests: make INCLUDE_DIR=/path/to/include ...
INCLUDE_DIR=$(ACENN_ROOT)
ASM_FILE=$(realpath ./common/start.S)
LINK_FILE=$(realpath ./common/firmware.lds)
EXTRA_INCLUDE_FLAGS=-I$(ACENN_ROOT)/common -I$(ACENN_ROOT)/stdlib
SCRIPT_DIR=$(realpath ./scripts)
BUILD_DIR=$(realpath ./build)
OBJECT_DIR=$(realpath ./build/object)
DEPENDENCY_DIR=$(realpath ./build/dep)
TESTCASE_DIR=$(realpath ../../testcase)

EXTRA_OBJ=

# Source files: .c and .cpp from SRC_DIR, plus shared common libs
C_FILE=$(wildcard ${SRC_DIR}/*.c)
C_FILE+=$(wildcard ${SRC_DIR}/*.cpp)
C_FILE+=$(wildcard $(ACENN_ROOT)/dma/*.cpp)
C_FILE+=$(wildcard $(ACENN_ROOT)/stdlib/*.cpp)

# Object list derived from C_FILE (handles both .c and .cpp)
OBJ_FILE=$(patsubst %.c,%.o,$(filter %.c,$(C_FILE)))
OBJ_FILE+=$(patsubst %.cpp,%.o,$(filter %.cpp,$(C_FILE)))

CFLAGS=-c -MD -MF $(BUILD_DIR)/dep.d -Os -ffreestanding -nostdlib \
	-ffunction-sections -fdata-sections -I$(INCLUDE_DIR) $(EXTRA_INCLUDE_FLAGS)
LDFLAGS=-MD -Os -ffreestanding -nostdlib \
	-Wl,-Bstatic,-T,$(LINK_FILE),-Map,$(BUILD_DIR)/$(patsubst %.elf,%.map,$(TARGET)),--strip-debug
LDFLAGS+=-Xlinker -verbose -Wl,--gc-sections

# extern Param (define harmless symbols by default; override per-case as needed)
COMPILE_MACRO1:=AA
COMPILE_MACRO2:=BB

# 确保 build 文件夹存在
build:
	mkdir -p ./build
	mkdir -p ./build/object
	mkdir -p ./build/dep

%.o: %.c | build
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(CFLAGS) $< -o $@ -D $(COMPILE_MACRO1) -D $(COMPILE_MACRO2)

%.o: %.cpp | build
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(CFLAGS) $< -o $@ -D $(COMPILE_MACRO1) -D $(COMPILE_MACRO2)

%.o: %.S | build
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(CFLAGS) $< -o $@ -D $(COMPILE_MACRO1) -D $(COMPILE_MACRO2)

# 静态链接库只能加在后面
all: build $(OBJ_FILE) $(patsubst %.S,%.o,$(ASM_FILE))
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(LDFLAGS) -o $(BUILD_DIR)/$(TARGET) $(OBJ_FILE) $(patsubst %.S,%.o,$(ASM_FILE)) $(EXTRA_OBJ) -lm -lc -lgcc
	$(OBJCOPY) -O binary $(BUILD_DIR)/$(TARGET) $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET))
	$(OBJDUMP) -d -a $(BUILD_DIR)/$(TARGET) > $(BUILD_DIR)/$(patsubst %.elf,%.txt,$(TARGET))
# 移动 .o 文件到 build/object
	@for file in $(OBJ_FILE) $(patsubst %.S,%.o,$(ASM_FILE)); do \
		if [ -f "$$file" ]; then \
			mv "$$file" $(OBJECT_DIR)/; \
		fi \
	done
# 移动 .d 文件到 build/dep
	@for file in $(patsubst %.c,%.d,$(filter %.c,$(C_FILE))) \
	             $(patsubst %.cpp,%.d,$(filter %.cpp,$(C_FILE))) \
	             $(patsubst %.S,%.d,$(ASM_FILE)); do \
		if [ -f "$$file" ]; then \
			mv "$$file" $(DEPENDENCY_DIR)/; \
		fi \
	done
	mkdir -p ./build/hex
	$(PYTHON) $(SCRIPT_DIR)/make_instr_hex.py $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET)) 5120 0x00000000 > ./build/hex/instruction.hex
	$(PYTHON) $(SCRIPT_DIR)/make_mem_hex.py $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET)) 8192 0x00005000   > ./build/hex/globala.hex
	$(PYTHON) $(SCRIPT_DIR)/make_mem_hex.py $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET)) 8192 0x20018000 	 > ./build/hex/globalb.hex
	$(PYTHON) $(SCRIPT_DIR)/make_mem_hex.py $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET)) 8192 0x20020000   > ./build/hex/globalc.hex
	$(PYTHON) $(SCRIPT_DIR)/make_mem_hex.py $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET)) 80896 0x00000000  > ./build/hex/flash.hex
	@echo "build done: SRC_DIR=$(SRC_DIR)  C_FILE=$(C_FILE)"

mod4:
	$(PYTHON) $(SCRIPT_DIR)/genhex_mod4.py ./build/hex/instruction.hex
	$(PYTHON) $(SCRIPT_DIR)/genhex_mod4.py ./build/hex/globala.hex
	$(PYTHON) $(SCRIPT_DIR)/genhex_mod4.py ./build/hex/globalb.hex
	$(PYTHON) $(SCRIPT_DIR)/genhex_mod4.py ./build/hex/globalc.hex
	$(PYTHON) $(SCRIPT_DIR)/genhex_mod4.py ./build/hex/flash.hex

clean:
	@rm -rf build
	@find . -maxdepth 4 -name "*.o" -o -name "*.d" | xargs rm -f 2>/dev/null; true
	@rm -f *.elf *.bin *.hex *.coe *.mif *.map *.log

help:
	@echo "Usage examples:"
	@echo "  make all SRC_DIR=tests/7_median          单个 case 编译"
	@echo "  bash my_testcase.sh <hw> testcases.txt   批量编译"
	@echo ""
	@echo "Override variables:"
	@echo "  ARCH=rv32imc_xcvnn_zicsr   使用 xcvnn 扩展指令集"
	@echo "  LINK_FILE=./common/firmware.lds   使用 NN 模型链接脚本"
	@echo "  INCLUDE_DIR=/path/to/include        NN 模型头文件路径"
