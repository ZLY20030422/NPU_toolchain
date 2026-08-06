OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    rom (x!raiw)  : ORIGIN = 0x00000000, LENGTH = 20k
	FLASH         : ORIGIN = 0x00005000, LENGTH = 236k
    ram   (rw!xai): ORIGIN = 0x20010000, LENGTH = 32k  /* 通用区 (heapvars/heap/stack) */
    ram_a (rw!xai): ORIGIN = 0x20018000, LENGTH = 32k  /* 奇数区 (Slice Share) */
    ram_b (rw!xai): ORIGIN = 0x20020000, LENGTH = 32k  /* 偶数区 (Slice Share) */
}

SECTIONS
{
/* ========================================================================= */
/* 1. 指令区 (.text) */
/* ========================================================================= */
    . = 0x00000000;
    __text_start__ = .;
    .text :
    {
        . = 0x00;
        KEEP(*(.resetslice))
        *(.setup_asm_section)
        *(.setup_c_section)
        KEEP(*(.start))
        . = 0x100;
        KEEP(*(.irq_text))
        *(.text*)
    } > rom
    . = ALIGN(4);
    __text_end__ = .;

/* ========================================================================= */
/* 2. 常规数据段 (.rodata, .data, .bss) - LMA 放在 FLASH 起始 */
/* ========================================================================= */
	.heap_vars : AT(ORIGIN(FLASH))
    {
        *(.heap_vars)
        . = ALIGN(16);
    } > ram
    
    .rodata : AT(LOADADDR(.heap_vars) + SIZEOF(.heap_vars))
    {
        __rodata_start__ = .;
        *(.rodata .rodata.* .gnu.linkonce.r.*)
        . = ALIGN(4);
        __rodata_end__ = .;
    } > ram

    .data : AT(LOADADDR(.rodata) + SIZEOF(.rodata))
    {
        __data_start__ = .;
        *(.data .data.* .gnu.linkonce.d.*)
        . = ALIGN(4);
        __data_end__ = .;
    } > ram

    .sdata : AT(LOADADDR(.data) + SIZEOF(.data))
    {
        __sdata_start__ = .;
        *(.sdata .sdata.* .gnu.linkonce.s.*)
        *(.srodata.cst16) *(.srodata.cst8) *(.srodata.cst4) *(.srodata.cst2) *(.srodata .srodata.*)
        . = ALIGN(4);
        __sdata_end__ = .;
    } > ram

    .got :
    {
        __got_start__ = .;
        *(.got .got.*)
        . = ALIGN(4);
        __got_end__ = .;
    } > ram

    .got.plt :
    {
        __got_plt_start__ = .;
        *(.got.plt)
        . = ALIGN(4);
        __got_plt_end__ = .;
    } > ram

    .sbss :
    {
        __sbss_start__ = .;
        *(.dynsbss)
        *(.sbss .sbss.* .gnu.linkonce.sb.*)
        *(.scommon)
        . = ALIGN(4);
        __sbss_end__ = .;
    } > ram

    .bss :
    {
        __bss_start__ = .;
        *(.dynbss)
        *(.bss .bss.* .gnu.linkonce.b.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end__ = .;
    } > ram

	__common_lma_end__ = ALIGN(LOADADDR(.bss) + SIZEOF(.bss), 16);

/* ========================================================================= */
/* 4. 其他杂项段 (.comment) */
/* ========================================================================= */
.comment : { *(.comment) } > ram

/* ========================================================================= */
/* 5. 堆栈配置 (Heap & Stack) */
/* ========================================================================= */
/* 堆区：紧跟在 bss 之后 */
linker_heap_start = 0x20012000;
linker_heap_end = 0x20016FFF;

/* 栈区：位于 ram 区域末尾 */
linker_stack_start = 0x20017000;
linker_stack_end = 0x20017FFC;

/* ========================================================================= */
/* 6. LMA VMA global move */
/* ========================================================================= */
NPU_FLASH_BASE = ORIGIN(FLASH);
NPU_RAM_BASE = ORIGIN(ram);
NPU_COPY_SIZE = __common_lma_end__ - ORIGIN(FLASH);

/* ========================================================================= */
/* 7. 丢弃段 (Discard unused sections) */
/* ========================================================================= */
/DISCARD/ :
{
    *(.note.GNU-stack)
    *(.gnu_debuglink)
    *(.gnu.lto_*)
    *(.riscv.attributes)
    *(.eh_frame*)
    *(.eh_frame_hdr)
    *(.rela.*)
}

} /* end of SECTIONS */
