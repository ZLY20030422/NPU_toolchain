// refer to https://github.com/hubbsvtgc/LearnRISC-V/blob/609cee346609f14d2f74aea823dd1655e3cd4300/boards/hifive1-revb/src/start.S#L55

.extern linker_stack_start; /* from linker scripts */
.extern linker_stack_end;   /* from linker scripts */
.extern __sbss_start__;     /* from linker scripts */
.extern __bss_end__;        /* from linker scripts */
.global _start; /* to be visible to linker */
.section .start

_start:
	/* set stack pointer */
        /* NOTE: linker_stack_end is the TOP (high address) of the stack region.
         * RISC-V stack grows downward, so SP must start at the HIGH address. */
        lui sp, %hi(linker_stack_end);
        addi sp, sp, %lo(linker_stack_end);
	la t0, __sbss_start__;
	la t1, __bss_end__;
1:
	bgeu t0, t1, 2f;
	sw zero, 0(t0);
	addi t0, t0, 4;
	j 1b;
2:

	/* jump to main C code */
	jal ra, main;

/* infinite loop */
j .
