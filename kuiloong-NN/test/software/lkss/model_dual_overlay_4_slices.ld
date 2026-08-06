/*
 * RV 模型切片双覆盖运行链接脚本 (dual_overlay.ld)
 * Slice 数量: 4
 * VMA 0x20010000 (ram_a): Slice 1, 3
 * VMA 0x20020000 (ram_b): Slice 2, 4
 */

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    rom (x!raiw)  : ORIGIN = 0x00000000, LENGTH = 16k
	FLASH         : ORIGIN = 0x00004000, LENGTH = 240k
    ram_a (rw!xai): ORIGIN = 0x20010000, LENGTH = 64k  /* 奇数 Slice 共享区 */
    ram_b (rw!xai): ORIGIN = 0x20020000, LENGTH = 64k  /* 偶数 Slice 共享区 */
    ram   (rw!xai): ORIGIN = 0x20030000, LENGTH = 64k  /* 其余通用区（栈、堆） */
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
        KEEP(*(.resetslice))
        *(.setup_asm_section)
        *(.setup_c_section)
        KEEP(*(.start))
        *(.text*)
    } > rom
    . = ALIGN(4);
/* ========================================================================= */
/* 2. Overlay 区 (Slice-specific rodata) */
/* ========================================================================= */
    . = 0x00004000;

    /* === 空白区 + heap_vars 参数 === */
    __BLANK_A_SIZE__      = 0x1000;  /* 新增 4KB 空白 */
    __HEAP_VARS_A_SIZE__  = 0x400;   /* 修改为 1KB */

    __BLANK_B_SIZE__      = 0x1000;
    __HEAP_VARS_B_SIZE__  = 0x400;

    /* ----------------------------- */
    /* A 区：heap_vars_a 及 overlay  */
    /* ----------------------------- */

    __heap_blank_a_lma_start__ = .;
    .heap_blank_a 0x20010000 : AT(__heap_blank_a_lma_start__) {
        KEEP(*(.heap_blank_a))
    } > ram_a

    . = __heap_blank_a_lma_start__ + __BLANK_A_SIZE__;
    __heap_vars_a_lma_start__ = .;

    .heap_vars_a 0x20011000 : AT(__heap_vars_a_lma_start__) {
        KEEP(*(.heap_vars_a))
    } > ram_a

    . = __heap_vars_a_lma_start__ + __HEAP_VARS_A_SIZE__;
    __rodata_a_lma_start__ = .;

    /* overlay 从 0x20010000 + 4KB(blank) + 1KB(heap) 开始 */
    OVERLAY (0x20010000 + __BLANK_A_SIZE__ + __HEAP_VARS_A_SIZE__) : AT(__rodata_a_lma_start__)
    SUBALIGN(16)
    {
        .slice1_rodata { KEEP(*(.slice1.rodata)) ; . = ALIGN(16);}
        .slice3_rodata { KEEP(*(.slice3.rodata)) ; . = ALIGN(16);}
        .slice5_rodata { KEEP(*(.slice5.rodata)) ; . = ALIGN(16);}
        .slice7_rodata { KEEP(*(.slice7.rodata)) ; . = ALIGN(16);}
        .slice9_rodata { KEEP(*(.slice9.rodata)) ; . = ALIGN(16);}
    } > ram_a

    . = ALIGN(4);
    __rodata_a_lma_end__ = .;

    /* ----------------------------- */
    /* B 区：heap_vars_b 及 overlay  */
    /* ----------------------------- */
    . = 0x00020000;

    __heap_blank_b_lma_start__ = .;
    .heap_blank_b 0x20020000 : AT(__heap_blank_b_lma_start__) {
        . = __BLANK_B_SIZE__;
    } > ram_b

    . = __heap_blank_b_lma_start__ + __BLANK_B_SIZE__;
    __heap_vars_b_lma_start__ = .;

    .heap_vars_b 0x20021000 : AT(__heap_vars_b_lma_start__) {
        KEEP(*(.heap_vars_b))
    } > ram_b

    . = __heap_vars_b_lma_start__ + __HEAP_VARS_B_SIZE__;
    __rodata_b_lma_start__ = .;

    OVERLAY (0x20020000 + __BLANK_B_SIZE__ + __HEAP_VARS_B_SIZE__) : AT(__rodata_b_lma_start__)
    SUBALIGN(16)
    {
        .slice2_rodata { KEEP(*(.slice2.rodata)) ; . = ALIGN(16);}
        .slice4_rodata { KEEP(*(.slice4.rodata)) ; . = ALIGN(16);}
        .slice6_rodata { KEEP(*(.slice6.rodata)) ; . = ALIGN(16);}
        .slice8_rodata { KEEP(*(.slice8.rodata)) ; . = ALIGN(16);}
    } > ram_b

    . = ALIGN(4);
    __rodata_b_lma_end__ = .;


/* ========================================================================= */
/* 4. 其他杂项段 (.comment) */
/* ========================================================================= */
.comment : { *(.comment) } > ram

/* ========================================================================= */
/* 5. Stack pointer & cleanup */
/* ========================================================================= */
linker_stack_start = 0x2001FFFC;

/* ========================================================================= */
/* 5. DMA Weight Addr */
/* ========================================================================= */

NPU_FLASH_BASE = 0x00040000;

__slice1_lma_start = LOADADDR(.slice1_rodata) + NPU_FLASH_BASE - (__BLANK_A_SIZE__ + __HEAP_VARS_A_SIZE__);
__slice2_lma_start = LOADADDR(.slice2_rodata) + NPU_FLASH_BASE - (__BLANK_B_SIZE__ + __HEAP_VARS_B_SIZE__);
__slice3_lma_start = LOADADDR(.slice3_rodata) + NPU_FLASH_BASE;
__slice4_lma_start = LOADADDR(.slice4_rodata) + NPU_FLASH_BASE;
__slice5_lma_start = LOADADDR(.slice5_rodata) + NPU_FLASH_BASE;
__slice6_lma_start = LOADADDR(.slice6_rodata) + NPU_FLASH_BASE;
__slice7_lma_start = LOADADDR(.slice7_rodata) + NPU_FLASH_BASE;
__slice8_lma_start = LOADADDR(.slice8_rodata) + NPU_FLASH_BASE;
__slice9_lma_start = LOADADDR(.slice9_rodata) + NPU_FLASH_BASE;

__slice1_vma_start = ADDR(.slice1_rodata) - (__BLANK_A_SIZE__ + __HEAP_VARS_A_SIZE__);
__slice2_vma_start = ADDR(.slice2_rodata) - (__BLANK_B_SIZE__ + __HEAP_VARS_B_SIZE__);
__slice3_vma_start = ADDR(.slice3_rodata);
__slice4_vma_start = ADDR(.slice4_rodata);
__slice5_vma_start = ADDR(.slice5_rodata);
__slice6_vma_start = ADDR(.slice6_rodata);
__slice7_vma_start = ADDR(.slice7_rodata);
__slice8_vma_start = ADDR(.slice8_rodata);
__slice9_vma_start = ADDR(.slice9_rodata);

__slice1_size = SIZEOF(.slice1_rodata) + __BLANK_A_SIZE__ + __HEAP_VARS_A_SIZE__;
__slice2_size = SIZEOF(.slice2_rodata) + __BLANK_B_SIZE__ + __HEAP_VARS_B_SIZE__;
__slice3_size = SIZEOF(.slice3_rodata);
__slice4_size = SIZEOF(.slice4_rodata);
__slice5_size = SIZEOF(.slice5_rodata);
__slice6_size = SIZEOF(.slice6_rodata);
__slice7_size = SIZEOF(.slice7_rodata);
__slice8_size = SIZEOF(.slice8_rodata);
__slice9_size = SIZEOF(.slice9_rodata);


/DISCARD/ :
{ *(.note.GNU-stack) *(.gnu_debuglink) *(.gnu.lto_*) *(.riscv.attributes) }

} /* end of SECTIONS */