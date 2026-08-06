
/*
 * RV 模型切片双覆盖运行链接脚本 (model_inference.lds)
 * 自动生成 - 由 generate_batch.py 生成
 * Slice 数量: 85
 * VMA 0x20018000-0x2002FFFF (ram_a): 奇数 Slice (1, 3, 5, 7, ...)
 * VMA 0x20030000-0x2004FFFF (ram_b): 偶数 Slice (2, 4, 6, 8, ...)
 */

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    rom (x!raiw)  : ORIGIN = 0x00000000, LENGTH = 20k
	FLASH         : ORIGIN = 0x00005000, LENGTH = 492k
    ram   (rw!xai): ORIGIN = 0x2000D000, LENGTH = 44k  /* 通用区(heapvars/heap/stack) */
    ram_a (rw!xai): ORIGIN = 0x20018000, LENGTH = 96k  /* 奇数 Slice Share */
    ram_b (rw!xai): ORIGIN = 0x20030000, LENGTH = 96k  /* 偶数 Slice Share */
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
/* 3. Overlay 区 (Slice-specific rodata) - 紧接常规数据段之后 */
/* ========================================================================= */

    /* 使用实际切片大小串接 LMA，避免窗口不足导致重叠 */
    __rodata_a_lma_start__ = __common_lma_end__;

    /* ----------------------------- */
    /* A 区： overlay (奇数 Slice) */
    /* ----------------------------- */

    OVERLAY 0x20018000 : AT(__rodata_a_lma_start__)
    SUBALIGN(16)
    {
        .slice1_rodata { KEEP(*(.slice1.rodata)) ; . = ALIGN(16);}
        .slice3_rodata { KEEP(*(.slice3.rodata)) ; . = ALIGN(16);}
        .slice5_rodata { KEEP(*(.slice5.rodata)) ; . = ALIGN(16);}
        .slice7_rodata { KEEP(*(.slice7.rodata)) ; . = ALIGN(16);}
        .slice9_rodata { KEEP(*(.slice9.rodata)) ; . = ALIGN(16);}
        .slice11_rodata { KEEP(*(.slice11.rodata)) ; . = ALIGN(16);}
        .slice13_rodata { KEEP(*(.slice13.rodata)) ; . = ALIGN(16);}
        .slice15_rodata { KEEP(*(.slice15.rodata)) ; . = ALIGN(16);}
        .slice17_rodata { KEEP(*(.slice17.rodata)) ; . = ALIGN(16);}
        .slice19_rodata { KEEP(*(.slice19.rodata)) ; . = ALIGN(16);}
        .slice21_rodata { KEEP(*(.slice21.rodata)) ; . = ALIGN(16);}
        .slice23_rodata { KEEP(*(.slice23.rodata)) ; . = ALIGN(16);}
        .slice25_rodata { KEEP(*(.slice25.rodata)) ; . = ALIGN(16);}
        .slice27_rodata { KEEP(*(.slice27.rodata)) ; . = ALIGN(16);}
        .slice29_rodata { KEEP(*(.slice29.rodata)) ; . = ALIGN(16);}
        .slice31_rodata { KEEP(*(.slice31.rodata)) ; . = ALIGN(16);}
        .slice33_rodata { KEEP(*(.slice33.rodata)) ; . = ALIGN(16);}
        .slice35_rodata { KEEP(*(.slice35.rodata)) ; . = ALIGN(16);}
        .slice37_rodata { KEEP(*(.slice37.rodata)) ; . = ALIGN(16);}
        .slice39_rodata { KEEP(*(.slice39.rodata)) ; . = ALIGN(16);}
        .slice41_rodata { KEEP(*(.slice41.rodata)) ; . = ALIGN(16);}
        .slice43_rodata { KEEP(*(.slice43.rodata)) ; . = ALIGN(16);}
        .slice45_rodata { KEEP(*(.slice45.rodata)) ; . = ALIGN(16);}
        .slice47_rodata { KEEP(*(.slice47.rodata)) ; . = ALIGN(16);}
        .slice49_rodata { KEEP(*(.slice49.rodata)) ; . = ALIGN(16);}
        .slice51_rodata { KEEP(*(.slice51.rodata)) ; . = ALIGN(16);}
        .slice53_rodata { KEEP(*(.slice53.rodata)) ; . = ALIGN(16);}
        .slice55_rodata { KEEP(*(.slice55.rodata)) ; . = ALIGN(16);}
        .slice57_rodata { KEEP(*(.slice57.rodata)) ; . = ALIGN(16);}
        .slice59_rodata { KEEP(*(.slice59.rodata)) ; . = ALIGN(16);}
        .slice61_rodata { KEEP(*(.slice61.rodata)) ; . = ALIGN(16);}
        .slice63_rodata { KEEP(*(.slice63.rodata)) ; . = ALIGN(16);}
        .slice65_rodata { KEEP(*(.slice65.rodata)) ; . = ALIGN(16);}
        .slice67_rodata { KEEP(*(.slice67.rodata)) ; . = ALIGN(16);}
        .slice69_rodata { KEEP(*(.slice69.rodata)) ; . = ALIGN(16);}
        .slice71_rodata { KEEP(*(.slice71.rodata)) ; . = ALIGN(16);}
        .slice73_rodata { KEEP(*(.slice73.rodata)) ; . = ALIGN(16);}
        .slice75_rodata { KEEP(*(.slice75.rodata)) ; . = ALIGN(16);}
        .slice77_rodata { KEEP(*(.slice77.rodata)) ; . = ALIGN(16);}
        .slice79_rodata { KEEP(*(.slice79.rodata)) ; . = ALIGN(16);}
        .slice81_rodata { KEEP(*(.slice81.rodata)) ; . = ALIGN(16);}
        .slice83_rodata { KEEP(*(.slice83.rodata)) ; . = ALIGN(16);}
        .slice85_rodata { KEEP(*(.slice85.rodata)) ; . = ALIGN(16);}
    } > ram_a

    __rodata_a_lma_end__ = ALIGN(LOADADDR(.slice85_rodata) + SIZEOF(.slice85_rodata), 16);

    /* ----------------------------- */
    /* B 区： overlay (偶数 Slice) */
    /* ----------------------------- */

    __rodata_b_lma_start__ = __rodata_a_lma_end__;

    OVERLAY 0x20030000 : AT(__rodata_b_lma_start__)
    SUBALIGN(16)
    {
        .slice2_rodata { KEEP(*(.slice2.rodata)) ; . = ALIGN(16);}
        .slice4_rodata { KEEP(*(.slice4.rodata)) ; . = ALIGN(16);}
        .slice6_rodata { KEEP(*(.slice6.rodata)) ; . = ALIGN(16);}
        .slice8_rodata { KEEP(*(.slice8.rodata)) ; . = ALIGN(16);}
        .slice10_rodata { KEEP(*(.slice10.rodata)) ; . = ALIGN(16);}
        .slice12_rodata { KEEP(*(.slice12.rodata)) ; . = ALIGN(16);}
        .slice14_rodata { KEEP(*(.slice14.rodata)) ; . = ALIGN(16);}
        .slice16_rodata { KEEP(*(.slice16.rodata)) ; . = ALIGN(16);}
        .slice18_rodata { KEEP(*(.slice18.rodata)) ; . = ALIGN(16);}
        .slice20_rodata { KEEP(*(.slice20.rodata)) ; . = ALIGN(16);}
        .slice22_rodata { KEEP(*(.slice22.rodata)) ; . = ALIGN(16);}
        .slice24_rodata { KEEP(*(.slice24.rodata)) ; . = ALIGN(16);}
        .slice26_rodata { KEEP(*(.slice26.rodata)) ; . = ALIGN(16);}
        .slice28_rodata { KEEP(*(.slice28.rodata)) ; . = ALIGN(16);}
        .slice30_rodata { KEEP(*(.slice30.rodata)) ; . = ALIGN(16);}
        .slice32_rodata { KEEP(*(.slice32.rodata)) ; . = ALIGN(16);}
        .slice34_rodata { KEEP(*(.slice34.rodata)) ; . = ALIGN(16);}
        .slice36_rodata { KEEP(*(.slice36.rodata)) ; . = ALIGN(16);}
        .slice38_rodata { KEEP(*(.slice38.rodata)) ; . = ALIGN(16);}
        .slice40_rodata { KEEP(*(.slice40.rodata)) ; . = ALIGN(16);}
        .slice42_rodata { KEEP(*(.slice42.rodata)) ; . = ALIGN(16);}
        .slice44_rodata { KEEP(*(.slice44.rodata)) ; . = ALIGN(16);}
        .slice46_rodata { KEEP(*(.slice46.rodata)) ; . = ALIGN(16);}
        .slice48_rodata { KEEP(*(.slice48.rodata)) ; . = ALIGN(16);}
        .slice50_rodata { KEEP(*(.slice50.rodata)) ; . = ALIGN(16);}
        .slice52_rodata { KEEP(*(.slice52.rodata)) ; . = ALIGN(16);}
        .slice54_rodata { KEEP(*(.slice54.rodata)) ; . = ALIGN(16);}
        .slice56_rodata { KEEP(*(.slice56.rodata)) ; . = ALIGN(16);}
        .slice58_rodata { KEEP(*(.slice58.rodata)) ; . = ALIGN(16);}
        .slice60_rodata { KEEP(*(.slice60.rodata)) ; . = ALIGN(16);}
        .slice62_rodata { KEEP(*(.slice62.rodata)) ; . = ALIGN(16);}
        .slice64_rodata { KEEP(*(.slice64.rodata)) ; . = ALIGN(16);}
        .slice66_rodata { KEEP(*(.slice66.rodata)) ; . = ALIGN(16);}
        .slice68_rodata { KEEP(*(.slice68.rodata)) ; . = ALIGN(16);}
        .slice70_rodata { KEEP(*(.slice70.rodata)) ; . = ALIGN(16);}
        .slice72_rodata { KEEP(*(.slice72.rodata)) ; . = ALIGN(16);}
        .slice74_rodata { KEEP(*(.slice74.rodata)) ; . = ALIGN(16);}
        .slice76_rodata { KEEP(*(.slice76.rodata)) ; . = ALIGN(16);}
        .slice78_rodata { KEEP(*(.slice78.rodata)) ; . = ALIGN(16);}
        .slice80_rodata { KEEP(*(.slice80.rodata)) ; . = ALIGN(16);}
        .slice82_rodata { KEEP(*(.slice82.rodata)) ; . = ALIGN(16);}
        .slice84_rodata { KEEP(*(.slice84.rodata)) ; . = ALIGN(16);}
    } > ram_b

    __rodata_b_lma_end__ = ALIGN(LOADADDR(.slice84_rodata) + SIZEOF(.slice84_rodata), 16);

/* ========================================================================= */
/* 4. 其他杂项段 (.comment) */
/* ========================================================================= */
.comment : { *(.comment) } > ram

/* ========================================================================= */
/* 5. 堆栈配置 (Heap & Stack) */
/* ========================================================================= */
/* 堆区：紧跟在 bss 之后 */
heap_stack_start = 0x2000F000;
heap_stack_end = 0x20016FFF;

/* 栈区：位于 ram 区域末尾 */
linker_stack_start = 0x20017000;
linker_stack_end = 0x20017FFC;

/* ========================================================================= */
/* 6. DMA Weight Addr */
/* ========================================================================= */

NPU_FLASH_BASE = 0x00005000;

__slice1_lma_start = LOADADDR(.slice1_rodata) + NPU_FLASH_BASE;
__slice2_lma_start = LOADADDR(.slice2_rodata) + NPU_FLASH_BASE;
__slice3_lma_start = LOADADDR(.slice3_rodata) + NPU_FLASH_BASE;
__slice4_lma_start = LOADADDR(.slice4_rodata) + NPU_FLASH_BASE;
__slice5_lma_start = LOADADDR(.slice5_rodata) + NPU_FLASH_BASE;
__slice6_lma_start = LOADADDR(.slice6_rodata) + NPU_FLASH_BASE;
__slice7_lma_start = LOADADDR(.slice7_rodata) + NPU_FLASH_BASE;
__slice8_lma_start = LOADADDR(.slice8_rodata) + NPU_FLASH_BASE;
__slice9_lma_start = LOADADDR(.slice9_rodata) + NPU_FLASH_BASE;
__slice10_lma_start = LOADADDR(.slice10_rodata) + NPU_FLASH_BASE;
__slice11_lma_start = LOADADDR(.slice11_rodata) + NPU_FLASH_BASE;
__slice12_lma_start = LOADADDR(.slice12_rodata) + NPU_FLASH_BASE;
__slice13_lma_start = LOADADDR(.slice13_rodata) + NPU_FLASH_BASE;
__slice14_lma_start = LOADADDR(.slice14_rodata) + NPU_FLASH_BASE;
__slice15_lma_start = LOADADDR(.slice15_rodata) + NPU_FLASH_BASE;
__slice16_lma_start = LOADADDR(.slice16_rodata) + NPU_FLASH_BASE;
__slice17_lma_start = LOADADDR(.slice17_rodata) + NPU_FLASH_BASE;
__slice18_lma_start = LOADADDR(.slice18_rodata) + NPU_FLASH_BASE;
__slice19_lma_start = LOADADDR(.slice19_rodata) + NPU_FLASH_BASE;
__slice20_lma_start = LOADADDR(.slice20_rodata) + NPU_FLASH_BASE;
__slice21_lma_start = LOADADDR(.slice21_rodata) + NPU_FLASH_BASE;
__slice22_lma_start = LOADADDR(.slice22_rodata) + NPU_FLASH_BASE;
__slice23_lma_start = LOADADDR(.slice23_rodata) + NPU_FLASH_BASE;
__slice24_lma_start = LOADADDR(.slice24_rodata) + NPU_FLASH_BASE;
__slice25_lma_start = LOADADDR(.slice25_rodata) + NPU_FLASH_BASE;
__slice26_lma_start = LOADADDR(.slice26_rodata) + NPU_FLASH_BASE;
__slice27_lma_start = LOADADDR(.slice27_rodata) + NPU_FLASH_BASE;
__slice28_lma_start = LOADADDR(.slice28_rodata) + NPU_FLASH_BASE;
__slice29_lma_start = LOADADDR(.slice29_rodata) + NPU_FLASH_BASE;
__slice30_lma_start = LOADADDR(.slice30_rodata) + NPU_FLASH_BASE;
__slice31_lma_start = LOADADDR(.slice31_rodata) + NPU_FLASH_BASE;
__slice32_lma_start = LOADADDR(.slice32_rodata) + NPU_FLASH_BASE;
__slice33_lma_start = LOADADDR(.slice33_rodata) + NPU_FLASH_BASE;
__slice34_lma_start = LOADADDR(.slice34_rodata) + NPU_FLASH_BASE;
__slice35_lma_start = LOADADDR(.slice35_rodata) + NPU_FLASH_BASE;
__slice36_lma_start = LOADADDR(.slice36_rodata) + NPU_FLASH_BASE;
__slice37_lma_start = LOADADDR(.slice37_rodata) + NPU_FLASH_BASE;
__slice38_lma_start = LOADADDR(.slice38_rodata) + NPU_FLASH_BASE;
__slice39_lma_start = LOADADDR(.slice39_rodata) + NPU_FLASH_BASE;
__slice40_lma_start = LOADADDR(.slice40_rodata) + NPU_FLASH_BASE;
__slice41_lma_start = LOADADDR(.slice41_rodata) + NPU_FLASH_BASE;
__slice42_lma_start = LOADADDR(.slice42_rodata) + NPU_FLASH_BASE;
__slice43_lma_start = LOADADDR(.slice43_rodata) + NPU_FLASH_BASE;
__slice44_lma_start = LOADADDR(.slice44_rodata) + NPU_FLASH_BASE;
__slice45_lma_start = LOADADDR(.slice45_rodata) + NPU_FLASH_BASE;
__slice46_lma_start = LOADADDR(.slice46_rodata) + NPU_FLASH_BASE;
__slice47_lma_start = LOADADDR(.slice47_rodata) + NPU_FLASH_BASE;
__slice48_lma_start = LOADADDR(.slice48_rodata) + NPU_FLASH_BASE;
__slice49_lma_start = LOADADDR(.slice49_rodata) + NPU_FLASH_BASE;
__slice50_lma_start = LOADADDR(.slice50_rodata) + NPU_FLASH_BASE;
__slice51_lma_start = LOADADDR(.slice51_rodata) + NPU_FLASH_BASE;
__slice52_lma_start = LOADADDR(.slice52_rodata) + NPU_FLASH_BASE;
__slice53_lma_start = LOADADDR(.slice53_rodata) + NPU_FLASH_BASE;
__slice54_lma_start = LOADADDR(.slice54_rodata) + NPU_FLASH_BASE;
__slice55_lma_start = LOADADDR(.slice55_rodata) + NPU_FLASH_BASE;
__slice56_lma_start = LOADADDR(.slice56_rodata) + NPU_FLASH_BASE;
__slice57_lma_start = LOADADDR(.slice57_rodata) + NPU_FLASH_BASE;
__slice58_lma_start = LOADADDR(.slice58_rodata) + NPU_FLASH_BASE;
__slice59_lma_start = LOADADDR(.slice59_rodata) + NPU_FLASH_BASE;
__slice60_lma_start = LOADADDR(.slice60_rodata) + NPU_FLASH_BASE;
__slice61_lma_start = LOADADDR(.slice61_rodata) + NPU_FLASH_BASE;
__slice62_lma_start = LOADADDR(.slice62_rodata) + NPU_FLASH_BASE;
__slice63_lma_start = LOADADDR(.slice63_rodata) + NPU_FLASH_BASE;
__slice64_lma_start = LOADADDR(.slice64_rodata) + NPU_FLASH_BASE;
__slice65_lma_start = LOADADDR(.slice65_rodata) + NPU_FLASH_BASE;
__slice66_lma_start = LOADADDR(.slice66_rodata) + NPU_FLASH_BASE;
__slice67_lma_start = LOADADDR(.slice67_rodata) + NPU_FLASH_BASE;
__slice68_lma_start = LOADADDR(.slice68_rodata) + NPU_FLASH_BASE;
__slice69_lma_start = LOADADDR(.slice69_rodata) + NPU_FLASH_BASE;
__slice70_lma_start = LOADADDR(.slice70_rodata) + NPU_FLASH_BASE;
__slice71_lma_start = LOADADDR(.slice71_rodata) + NPU_FLASH_BASE;
__slice72_lma_start = LOADADDR(.slice72_rodata) + NPU_FLASH_BASE;
__slice73_lma_start = LOADADDR(.slice73_rodata) + NPU_FLASH_BASE;
__slice74_lma_start = LOADADDR(.slice74_rodata) + NPU_FLASH_BASE;
__slice75_lma_start = LOADADDR(.slice75_rodata) + NPU_FLASH_BASE;
__slice76_lma_start = LOADADDR(.slice76_rodata) + NPU_FLASH_BASE;
__slice77_lma_start = LOADADDR(.slice77_rodata) + NPU_FLASH_BASE;
__slice78_lma_start = LOADADDR(.slice78_rodata) + NPU_FLASH_BASE;
__slice79_lma_start = LOADADDR(.slice79_rodata) + NPU_FLASH_BASE;
__slice80_lma_start = LOADADDR(.slice80_rodata) + NPU_FLASH_BASE;
__slice81_lma_start = LOADADDR(.slice81_rodata) + NPU_FLASH_BASE;
__slice82_lma_start = LOADADDR(.slice82_rodata) + NPU_FLASH_BASE;
__slice83_lma_start = LOADADDR(.slice83_rodata) + NPU_FLASH_BASE;
__slice84_lma_start = LOADADDR(.slice84_rodata) + NPU_FLASH_BASE;
__slice85_lma_start = LOADADDR(.slice85_rodata) + NPU_FLASH_BASE;

__slice1_vma_start = ADDR(.slice1_rodata);
__slice2_vma_start = ADDR(.slice2_rodata);
__slice3_vma_start = ADDR(.slice3_rodata);
__slice4_vma_start = ADDR(.slice4_rodata);
__slice5_vma_start = ADDR(.slice5_rodata);
__slice6_vma_start = ADDR(.slice6_rodata);
__slice7_vma_start = ADDR(.slice7_rodata);
__slice8_vma_start = ADDR(.slice8_rodata);
__slice9_vma_start = ADDR(.slice9_rodata);
__slice10_vma_start = ADDR(.slice10_rodata);
__slice11_vma_start = ADDR(.slice11_rodata);
__slice12_vma_start = ADDR(.slice12_rodata);
__slice13_vma_start = ADDR(.slice13_rodata);
__slice14_vma_start = ADDR(.slice14_rodata);
__slice15_vma_start = ADDR(.slice15_rodata);
__slice16_vma_start = ADDR(.slice16_rodata);
__slice17_vma_start = ADDR(.slice17_rodata);
__slice18_vma_start = ADDR(.slice18_rodata);
__slice19_vma_start = ADDR(.slice19_rodata);
__slice20_vma_start = ADDR(.slice20_rodata);
__slice21_vma_start = ADDR(.slice21_rodata);
__slice22_vma_start = ADDR(.slice22_rodata);
__slice23_vma_start = ADDR(.slice23_rodata);
__slice24_vma_start = ADDR(.slice24_rodata);
__slice25_vma_start = ADDR(.slice25_rodata);
__slice26_vma_start = ADDR(.slice26_rodata);
__slice27_vma_start = ADDR(.slice27_rodata);
__slice28_vma_start = ADDR(.slice28_rodata);
__slice29_vma_start = ADDR(.slice29_rodata);
__slice30_vma_start = ADDR(.slice30_rodata);
__slice31_vma_start = ADDR(.slice31_rodata);
__slice32_vma_start = ADDR(.slice32_rodata);
__slice33_vma_start = ADDR(.slice33_rodata);
__slice34_vma_start = ADDR(.slice34_rodata);
__slice35_vma_start = ADDR(.slice35_rodata);
__slice36_vma_start = ADDR(.slice36_rodata);
__slice37_vma_start = ADDR(.slice37_rodata);
__slice38_vma_start = ADDR(.slice38_rodata);
__slice39_vma_start = ADDR(.slice39_rodata);
__slice40_vma_start = ADDR(.slice40_rodata);
__slice41_vma_start = ADDR(.slice41_rodata);
__slice42_vma_start = ADDR(.slice42_rodata);
__slice43_vma_start = ADDR(.slice43_rodata);
__slice44_vma_start = ADDR(.slice44_rodata);
__slice45_vma_start = ADDR(.slice45_rodata);
__slice46_vma_start = ADDR(.slice46_rodata);
__slice47_vma_start = ADDR(.slice47_rodata);
__slice48_vma_start = ADDR(.slice48_rodata);
__slice49_vma_start = ADDR(.slice49_rodata);
__slice50_vma_start = ADDR(.slice50_rodata);
__slice51_vma_start = ADDR(.slice51_rodata);
__slice52_vma_start = ADDR(.slice52_rodata);
__slice53_vma_start = ADDR(.slice53_rodata);
__slice54_vma_start = ADDR(.slice54_rodata);
__slice55_vma_start = ADDR(.slice55_rodata);
__slice56_vma_start = ADDR(.slice56_rodata);
__slice57_vma_start = ADDR(.slice57_rodata);
__slice58_vma_start = ADDR(.slice58_rodata);
__slice59_vma_start = ADDR(.slice59_rodata);
__slice60_vma_start = ADDR(.slice60_rodata);
__slice61_vma_start = ADDR(.slice61_rodata);
__slice62_vma_start = ADDR(.slice62_rodata);
__slice63_vma_start = ADDR(.slice63_rodata);
__slice64_vma_start = ADDR(.slice64_rodata);
__slice65_vma_start = ADDR(.slice65_rodata);
__slice66_vma_start = ADDR(.slice66_rodata);
__slice67_vma_start = ADDR(.slice67_rodata);
__slice68_vma_start = ADDR(.slice68_rodata);
__slice69_vma_start = ADDR(.slice69_rodata);
__slice70_vma_start = ADDR(.slice70_rodata);
__slice71_vma_start = ADDR(.slice71_rodata);
__slice72_vma_start = ADDR(.slice72_rodata);
__slice73_vma_start = ADDR(.slice73_rodata);
__slice74_vma_start = ADDR(.slice74_rodata);
__slice75_vma_start = ADDR(.slice75_rodata);
__slice76_vma_start = ADDR(.slice76_rodata);
__slice77_vma_start = ADDR(.slice77_rodata);
__slice78_vma_start = ADDR(.slice78_rodata);
__slice79_vma_start = ADDR(.slice79_rodata);
__slice80_vma_start = ADDR(.slice80_rodata);
__slice81_vma_start = ADDR(.slice81_rodata);
__slice82_vma_start = ADDR(.slice82_rodata);
__slice83_vma_start = ADDR(.slice83_rodata);
__slice84_vma_start = ADDR(.slice84_rodata);
__slice85_vma_start = ADDR(.slice85_rodata);

__slice1_size = SIZEOF(.slice1_rodata);
__slice2_size = SIZEOF(.slice2_rodata);
__slice3_size = SIZEOF(.slice3_rodata);
__slice4_size = SIZEOF(.slice4_rodata);
__slice5_size = SIZEOF(.slice5_rodata);
__slice6_size = SIZEOF(.slice6_rodata);
__slice7_size = SIZEOF(.slice7_rodata);
__slice8_size = SIZEOF(.slice8_rodata);
__slice9_size = SIZEOF(.slice9_rodata);
__slice10_size = SIZEOF(.slice10_rodata);
__slice11_size = SIZEOF(.slice11_rodata);
__slice12_size = SIZEOF(.slice12_rodata);
__slice13_size = SIZEOF(.slice13_rodata);
__slice14_size = SIZEOF(.slice14_rodata);
__slice15_size = SIZEOF(.slice15_rodata);
__slice16_size = SIZEOF(.slice16_rodata);
__slice17_size = SIZEOF(.slice17_rodata);
__slice18_size = SIZEOF(.slice18_rodata);
__slice19_size = SIZEOF(.slice19_rodata);
__slice20_size = SIZEOF(.slice20_rodata);
__slice21_size = SIZEOF(.slice21_rodata);
__slice22_size = SIZEOF(.slice22_rodata);
__slice23_size = SIZEOF(.slice23_rodata);
__slice24_size = SIZEOF(.slice24_rodata);
__slice25_size = SIZEOF(.slice25_rodata);
__slice26_size = SIZEOF(.slice26_rodata);
__slice27_size = SIZEOF(.slice27_rodata);
__slice28_size = SIZEOF(.slice28_rodata);
__slice29_size = SIZEOF(.slice29_rodata);
__slice30_size = SIZEOF(.slice30_rodata);
__slice31_size = SIZEOF(.slice31_rodata);
__slice32_size = SIZEOF(.slice32_rodata);
__slice33_size = SIZEOF(.slice33_rodata);
__slice34_size = SIZEOF(.slice34_rodata);
__slice35_size = SIZEOF(.slice35_rodata);
__slice36_size = SIZEOF(.slice36_rodata);
__slice37_size = SIZEOF(.slice37_rodata);
__slice38_size = SIZEOF(.slice38_rodata);
__slice39_size = SIZEOF(.slice39_rodata);
__slice40_size = SIZEOF(.slice40_rodata);
__slice41_size = SIZEOF(.slice41_rodata);
__slice42_size = SIZEOF(.slice42_rodata);
__slice43_size = SIZEOF(.slice43_rodata);
__slice44_size = SIZEOF(.slice44_rodata);
__slice45_size = SIZEOF(.slice45_rodata);
__slice46_size = SIZEOF(.slice46_rodata);
__slice47_size = SIZEOF(.slice47_rodata);
__slice48_size = SIZEOF(.slice48_rodata);
__slice49_size = SIZEOF(.slice49_rodata);
__slice50_size = SIZEOF(.slice50_rodata);
__slice51_size = SIZEOF(.slice51_rodata);
__slice52_size = SIZEOF(.slice52_rodata);
__slice53_size = SIZEOF(.slice53_rodata);
__slice54_size = SIZEOF(.slice54_rodata);
__slice55_size = SIZEOF(.slice55_rodata);
__slice56_size = SIZEOF(.slice56_rodata);
__slice57_size = SIZEOF(.slice57_rodata);
__slice58_size = SIZEOF(.slice58_rodata);
__slice59_size = SIZEOF(.slice59_rodata);
__slice60_size = SIZEOF(.slice60_rodata);
__slice61_size = SIZEOF(.slice61_rodata);
__slice62_size = SIZEOF(.slice62_rodata);
__slice63_size = SIZEOF(.slice63_rodata);
__slice64_size = SIZEOF(.slice64_rodata);
__slice65_size = SIZEOF(.slice65_rodata);
__slice66_size = SIZEOF(.slice66_rodata);
__slice67_size = SIZEOF(.slice67_rodata);
__slice68_size = SIZEOF(.slice68_rodata);
__slice69_size = SIZEOF(.slice69_rodata);
__slice70_size = SIZEOF(.slice70_rodata);
__slice71_size = SIZEOF(.slice71_rodata);
__slice72_size = SIZEOF(.slice72_rodata);
__slice73_size = SIZEOF(.slice73_rodata);
__slice74_size = SIZEOF(.slice74_rodata);
__slice75_size = SIZEOF(.slice75_rodata);
__slice76_size = SIZEOF(.slice76_rodata);
__slice77_size = SIZEOF(.slice77_rodata);
__slice78_size = SIZEOF(.slice78_rodata);
__slice79_size = SIZEOF(.slice79_rodata);
__slice80_size = SIZEOF(.slice80_rodata);
__slice81_size = SIZEOF(.slice81_rodata);
__slice82_size = SIZEOF(.slice82_rodata);
__slice83_size = SIZEOF(.slice83_rodata);
__slice84_size = SIZEOF(.slice84_rodata);
__slice85_size = SIZEOF(.slice85_rodata);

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
    *(.got .got.*)
    *(.got.plt)
    *(.eh_frame_hdr)
    *(.rela.*)
}

} /* end of SECTIONS */
