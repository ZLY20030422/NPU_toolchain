# Generic standalone build overlay for operator-task entry points.
#
# Run from kuiloong-NN/test/software/app. TASK is the source filename without
# the .cpp suffix, for example:
#   make -f Makefile -f operator_tasks/operator_tasks.mk \
#     operator-task TASK=matmul

OPERATOR_TASK_GOALS := operator-task operator-task-all operator-task-run
OPERATOR_TASK_NAMES := $(patsubst %.cpp,%,$(notdir $(wildcard ./operator_tasks/*.cpp)))
OPERATOR_TASK_SIM_DIR ?= ../../../../kuiloong-sim

ifneq ($(filter $(OPERATOR_TASK_GOALS),$(MAKECMDGOALS)),)
ifeq ($(strip $(TASK)),)
$(error TASK is required; use TASK=<operator source name without .cpp>)
endif

ifeq ($(filter $(TASK),$(OPERATOR_TASK_NAMES)),)
$(error unknown TASK '$(TASK)'; available tasks: $(OPERATOR_TASK_NAMES))
endif
OPERATOR_TASK_SOURCE := ./operator_tasks/$(TASK).cpp

# Override only this make invocation. The repository Makefile remains
# unchanged and its normal build continues to select the original main.cpp.
override C_FILE := $(OPERATOR_TASK_SOURCE)
override C_FILE += $(wildcard ./benchmark/*.cpp)
override C_FILE += $(wildcard $(INCLUDE_DIR)/common/*.cpp)
override C_FILE += $(wildcard $(INCLUDE_DIR)/stdlib/*.cpp)
override C_FILE += $(wildcard $(INCLUDE_DIR)/scalar/*.cpp)
override C_FILE += $(wildcard $(INCLUDE_DIR)/wrapper/*.cpp)
endif

.PHONY: operator-task
operator-task:
	$(MAKE) -f Makefile -f operator_tasks/operator_tasks.mk operator-task-all -B TASK=$(TASK)
	$(PYTHON) scripts/split_firmware_bin.py

# One-command acceptance run for an independent operator task.  The simulator
# reaches ebreak after the program prints its final result and then reports an
# EOF on non-interactive stdin; check the UART final marker rather than that
# expected post-ebreak exit status.
.PHONY: operator-task-run
operator-task-run: operator-task
	@cp build/firmware.txt build/instruction.hex build/memory.hex \
		$(OPERATOR_TASK_SIM_DIR)/firmware/gcc_backend/
	@cd $(OPERATOR_TASK_SIM_DIR) && \
		$(PYTHON) main_config.py --case gcc_backend </dev/null || true
	@grep -q "OPERATOR_TASK_FINAL PASS" \
		$(OPERATOR_TASK_SIM_DIR)/log/gcc_backend.log || \
		{ echo "operator task failed: inspect $(OPERATOR_TASK_SIM_DIR)/log/gcc_backend.log"; exit 1; }
	@grep -E "REF_CYCLES|SAU_CYCLES|OPERATOR_TASK_PERF|OPERATOR_TASK_FINAL" \
		$(OPERATOR_TASK_SIM_DIR)/log/gcc_backend.log

# The original `all` prerequisites are expanded while the repository Makefile
# is parsed, before this overlay replaces C_FILE. Use an independent target so
# the selected operator entry is linked without compiling the original main.
.PHONY: operator-task-all
operator-task-all: build $(patsubst %.cpp,%.o,$(C_FILE)) $(patsubst %.S,%.o,$(ASM_FILE))
	$(CC) -mabi=$(ABI) -march=$(ARCH) $(LDFLAGS) -o $(BUILD_DIR)/$(TARGET) $(patsubst %.cpp,%.o,$(C_FILE)) $(patsubst %.S,%.o,$(ASM_FILE)) -lm -lc -lgcc
	$(OBJCOPY) -O binary $(BUILD_DIR)/$(TARGET) $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET))
	$(OBJDUMP) -d -a $(BUILD_DIR)/$(TARGET) > $(BUILD_DIR)/$(patsubst %.elf,%.txt,$(TARGET))
	@for file in $(patsubst %.cpp,%.o,$(C_FILE)) $(patsubst %.S,%.o,$(ASM_FILE)); do \
		if [ -f "$$file" ]; then mv "$$file" $(BUILD_DIR)/; fi; \
	done
	$(PYTHON) $(SCRIPT_DIR)/make_instr_hex.py $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET)) 65536 0x00000000 > $(BUILD_DIR)/instruction.hex
	$(PYTHON) $(SCRIPT_DIR)/make_mem_hex.py $(BUILD_DIR)/$(patsubst %.elf,%.bin,$(TARGET)) 65536 0x20000000 > $(BUILD_DIR)/memory.hex

.PHONY: list-operator-tasks
list-operator-tasks:
	@for name in $(OPERATOR_TASK_NAMES); do printf '%s\n' "$$name"; done
