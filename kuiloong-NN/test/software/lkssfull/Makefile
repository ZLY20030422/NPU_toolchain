CC=riscv32-unknown-linux-gnu-gcc
OBJCOPY=riscv32-unknown-linux-gnu-objcopy
OBJDUMP=riscv32-unknown-linux-gnu-objdump
PYTHON=python3
ABI=ilp32
ARCH=rv32imc_xcvnn_zicsr

.PHONY: all build clean mod4 help

SRC_DIR=.
INCLUDE_DIR=$(realpath ../../../acenn)
SCRIPT_DIR=$(realpath ./scripts)
BUILD_DIR=$(realpath ./build)
OBJECT_DIR=$(realpath ./build/object)
DEPENDENCY_DIR=$(realpath ./build/dep)
TESTCASE_DIR=$(realpath ../../testcase)
NN_DIR=$(realpath $(SRC_DIR)/nn2)

TARGET=firmware.elf
C_FILE=$(wildcard $(SRC_DIR)/*.cpp)
C_FILE+=$(wildcard $(INCLUDE_DIR)/dma/*.cpp)
C_FILE+=$(wildcard $(INCLUDE_DIR)/common/*.cpp)
C_FILE+=$(wildcard $(INCLUDE_DIR)/stdlib/*.cpp)
C_FILE+=$(wildcard $(INCLUDE_DIR)/scalar/*.cpp)
C_FILE+=$(wildcard $(INCLUDE_DIR)/wrapper/*.cpp)
LINK_FILE=$(if $(wildcard $(SRC_DIR)/model_inference.lds),$(realpath $(SRC_DIR)/model_inference.lds),$(realpath ./model_inference.lds))
ASM_FILE=$(realpath ./common/start.S)
NN_FILE=$(if $(NN_DIR),$(wildcard $(NN_DIR)/*.o),)
PACKED_SLICE_WEIGHTS ?= 0
PACKED_DIR=$(BUILD_DIR)/packed
PACKED_WEIGHTS_ASM=$(PACKED_DIR)/slice_weights_packed.S
PACKED_WEIGHTS_OBJ=$(PACKED_DIR)/slice_weights_packed.o
PACKED_WEIGHTS_REPORT=$(PACKED_DIR)/packed_weights_report.txt
PACKED_LINK_OBJS=$(if $(filter 1,$(PACKED_SLICE_WEIGHTS)),$(PACKED_WEIGHTS_OBJ),)


# CFLAGS=-c -MD -MF $(BUILD_DIR)/acenn.d -Os -ffreestanding -nostdlib -ffunction-sections -fdata-sections -I$(INCLUDE_DIR) -I$(INCLUDE_DIR)/stdlib
CFLAGS=-c -MD -MF $(BUILD_DIR)/acenn.d -Os -ffreestanding -nostdlib -ffunction-sections -fdata-sections -I$(INCLUDE_DIR) -I$(INCLUDE_DIR)/stdlib -I$(SRC_DIR)/nn2
CFLAGS+= -fmacro-prefix-map=$(INCLUDE_DIR)=acenn
RELEASE_FLAGS ?= -DKUILOONG_NO_VEU_MEMCPY -DKUILOONG_NODEBUG
CFLAGS+= $(RELEASE_FLAGS)
ifeq ($(PACKED_SLICE_WEIGHTS),1)
CFLAGS+= -DKUILOONG_PACKED_SLICE_WEIGHTS
endif

LDFLAGS=-MD -Os -ffreestanding -nostdlib -Wl,-Bstatic,-T,$(LINK_FILE),-Map,$(BUILD_DIR)/$(patsubst %.elf,%.map,$(TARGET)),--strip-debug 
LDFLAGS+=-Xlinker -verbose -Wl,--gc-sections

# extern Param
COMPILE_MACRO1:=AA
COMPILE_MACRO2:=BB
COMPILE_DEFINES = $(foreach macro,$(strip $(COMPILE_MACRO1) $(COMPILE_MACRO2)),-D$(macro))

# 确保 build 文件夹存在
build:
	mkdir -p ./build
	mkdir -p ./build/object
	mkdir -p ./build/dep
	mkdir -p ./build/packed

# 修改规则，将 .o 文件生成到 build 文件夹下且文件名不带路径前缀
%.o: %.cpp | $(BUILD_DIR)
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(CFLAGS) $< -o $@ $(COMPILE_DEFINES)

%.o: %.S | $(BUILD_DIR)
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(CFLAGS) $< -o $@ $(COMPILE_DEFINES)

$(PACKED_WEIGHTS_ASM): build $(NN_FILE)
	$(PYTHON) $(SCRIPT_DIR)/pack_slice_weights.py --nn-dir $(NN_DIR) --out-dir $(PACKED_DIR) --objcopy $(OBJCOPY) --asm-out $(PACKED_WEIGHTS_ASM) --report-out $(PACKED_WEIGHTS_REPORT)

$(PACKED_WEIGHTS_OBJ): $(PACKED_WEIGHTS_ASM)
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(CFLAGS) $< -o $@ $(COMPILE_DEFINES)

# 静态链接库只能加在后面
all: build $(patsubst %.cpp,%.o,$(C_FILE)) $(patsubst %.S,%.o,$(ASM_FILE)) $(PACKED_LINK_OBJS)
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(LDFLAGS) -o $(BUILD_DIR)/$(TARGET) $(patsubst %.cpp,%.o,$(C_FILE)) $(patsubst %.S,%.o,$(ASM_FILE)) $(NN_FILE) $(PACKED_LINK_OBJS) -lm -lc -lgcc
	$(OBJCOPY) -O binary $(BUILD_DIR)/$(TARGET) $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET))
	$(OBJDUMP) -d -a $(BUILD_DIR)/$(TARGET) > $(BUILD_DIR)/$(patsubst %.elf,%.txt,$(TARGET))
# 移动 .o 文件到 build 文件夹
	@for file in $(patsubst %.cpp,%.o,$(C_FILE)) $(patsubst %.S,%.o,$(ASM_FILE)); do \
		if [ -f "$$file" ]; then \
			mv "$$file" $(OBJECT_DIR)/; \
		fi \
	done
# 移动 .d 文件到 build 文件夹
	@for file in $(patsubst %.cpp,%.d,$(C_FILE)) $(patsubst %.S,%.d,$(ASM_FILE)); do \
		if [ -f "$$file" ]; then \
			mv "$$file" $(DEPENDENCY_DIR)/; \
		fi \
	done
	$(PYTHON) $(SCRIPT_DIR)/make_hex_pipeline.py build-all --bin $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET)) --out-dir $(BUILD_DIR)
	echo "my cfile = $(C_FILE)"

mod4:
	$(PYTHON) $(SCRIPT_DIR)/make_hex_pipeline.py mod4-all --out-dir $(BUILD_DIR)

clean:
	@rm -rf build
	@rm -rf *.o ../../../acenn/*.o ../../../acenn/*.o *.d ../../../acenn/*.d *.elf *.bin *.hex *.coe *.mif *.map *.txt ../*.hex *.log
	@rm -rf ../support/*.d ../support/*.o

help:
	@echo "no help"
