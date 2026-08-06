// refer to https://github.com/hubbsvtgc/LearnRISC-V/blob/609cee346609f14d2f74aea823dd1655e3cd4300/boards/hifive1-revb/src/start.S#L55

.extern linker_stack_start; /* from linker scripts */
.extern setup;

.global _resetslice;
.global _setup;
.global _start;



.equ STACK_EXTRA_OFFSET, 0x10000

/* macro : set sp = linker_stack_start (+ offset) */
.macro SET_SP_COND flag_reg=req
	/* load base addr */
	lui sp, %hi(linker_stack_start)
	addi sp, sp, %lo(linker_stack_start)

	/* if flag_reg == x0, skip adding offset */
	beqz \flag_reg, SET_SP_COND_EXIT

	/* 加上偏移 0x10000 */
	li t0, STACK_EXTRA_OFFSET
	add sp, sp, t0
.endm


.section .resetslice, "ax"
_resetslice:
	/* set flag reg */
	li  a0,1;

	/* jump to setup */
	jal ra, _setup;

.section .setup_asm_section, "ax"
_setup:
	/* set stack pointer */
	andi t1, a0, 1;
	// SET_SP_COND t1;

	lui sp, %hi(linker_stack_start);
	addi sp, sp, %lo(linker_stack_start);
	beqz t1, SET_SP_COND_setup;
	li t0, STACK_EXTRA_OFFSET;
	add sp, sp, t0;
SET_SP_COND_setup:
	/* jump to setup C code */
	jal ra, setup;
	jal ra, _start;

.section .start, "ax"
_start:

	/* set stack pointer */
	andi t1, a0, 1;
	// SET_SP_COND t1;

	lui sp, %hi(linker_stack_start);
	addi sp, sp, %lo(linker_stack_start);
	beqz t1, SET_SP_COND_main;
	li t0, STACK_EXTRA_OFFSET;
	add sp, sp, t0;
SET_SP_COND_main:
	/* jump to main C code */
	jal ra, main;
	jal ra, _setup;

/* infinite loop */
j .