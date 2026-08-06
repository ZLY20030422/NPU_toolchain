
/*
 * RV 模型切片双覆盖运行链接脚本 (model_inference.lds)
 * 自动生成 - 由 generate_batch.py 生成
 * Slice 数量: 40
 * VMA 0x20018000-0x2001FFFF (ram_a): 奇数 Slice (1, 3, 5, 7, ...)
 * VMA 0x20020000-0x2002FFFF (ram_b): 偶数 Slice (2, 4, 6, 8, ...)
 */

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    rom   : ORIGIN = 0x00000000, LENGTH = 20k
	FLASH : ORIGIN = 0x00005000, LENGTH = 236k
    ram   (rw!xai): ORIGIN = 0x2000D000, LENGTH = 44k  /* 通用区 (heapvars/heap/stack) */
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
    .text : AT(ORIGIN(rom))
    {
        KEEP(*(.resetslice))
        *(.setup_asm_section)
        *(.setup_c_section)
        KEEP(*(.start))
        *(.text*)
    }
    . = ALIGN(4);
    __text_end__ = .;
    ASSERT(SIZEOF(.text) <= LENGTH(rom), "ROM .text overflows the configured instruction bank")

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
    } > ram_a

    __rodata_a_lma_end__ = ALIGN(__rodata_a_lma_start__
        + SIZEOF(.slice1_rodata)
        + SIZEOF(.slice3_rodata)
        + SIZEOF(.slice5_rodata)
        + SIZEOF(.slice7_rodata)
        + SIZEOF(.slice9_rodata)
        + SIZEOF(.slice11_rodata)
        + SIZEOF(.slice13_rodata)
        + SIZEOF(.slice15_rodata)
        + SIZEOF(.slice17_rodata)
        + SIZEOF(.slice19_rodata)
        + SIZEOF(.slice21_rodata)
        + SIZEOF(.slice23_rodata)
        + SIZEOF(.slice25_rodata)
        + SIZEOF(.slice27_rodata)
        + SIZEOF(.slice29_rodata)
        + SIZEOF(.slice31_rodata)
        + SIZEOF(.slice33_rodata)
        + SIZEOF(.slice35_rodata)
        + SIZEOF(.slice37_rodata)
        + SIZEOF(.slice39_rodata)
        , 16);

    /* ----------------------------- */
    /* B 区： overlay (偶数 Slice) */
    /* ----------------------------- */

    __rodata_b_lma_start__ = __rodata_a_lma_end__;

    OVERLAY 0x20020000 : AT(__rodata_b_lma_start__)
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
    } > ram_b

    __rodata_b_lma_end__ = ALIGN(__rodata_b_lma_start__
        + SIZEOF(.slice2_rodata)
        + SIZEOF(.slice4_rodata)
        + SIZEOF(.slice6_rodata)
        + SIZEOF(.slice8_rodata)
        + SIZEOF(.slice10_rodata)
        + SIZEOF(.slice12_rodata)
        + SIZEOF(.slice14_rodata)
        + SIZEOF(.slice16_rodata)
        + SIZEOF(.slice18_rodata)
        + SIZEOF(.slice20_rodata)
        + SIZEOF(.slice22_rodata)
        + SIZEOF(.slice24_rodata)
        + SIZEOF(.slice26_rodata)
        + SIZEOF(.slice28_rodata)
        + SIZEOF(.slice30_rodata)
        + SIZEOF(.slice32_rodata)
        + SIZEOF(.slice34_rodata)
        + SIZEOF(.slice36_rodata)
        + SIZEOF(.slice38_rodata)
        + SIZEOF(.slice40_rodata)
        , 16);

/* ========================================================================= */
/* 4. 其他杂项段 (.comment) */
/* ========================================================================= */
.comment : { *(.comment) } > ram

/* ========================================================================= */
/* 5. 堆栈配置 (Heap & Stack) */
/* ========================================================================= */
/* 堆区：紧跟在 bss 之后 */
linker_heap_start = 0x2000F000;
linker_heap_end = 0x20016FFF;

/* 栈区：位于 ram 区域末尾 */
linker_stack_start = 0x20017000;
linker_stack_end = 0x20017FFC;

/* ========================================================================= */
/* 6. DMA Weight Addr */
/* ========================================================================= */

NPU_FLASH_BASE = 0x00005000;

/* LOADADDR already includes the FLASH origin and section offset. */
__slice1_lma_start = LOADADDR(.slice1_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice2_lma_start = LOADADDR(.slice2_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice3_lma_start = LOADADDR(.slice3_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice4_lma_start = LOADADDR(.slice4_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice5_lma_start = LOADADDR(.slice5_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice6_lma_start = LOADADDR(.slice6_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice7_lma_start = LOADADDR(.slice7_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice8_lma_start = LOADADDR(.slice8_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice9_lma_start = LOADADDR(.slice9_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice10_lma_start = LOADADDR(.slice10_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice11_lma_start = LOADADDR(.slice11_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice12_lma_start = LOADADDR(.slice12_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice13_lma_start = LOADADDR(.slice13_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice14_lma_start = LOADADDR(.slice14_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice15_lma_start = LOADADDR(.slice15_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice16_lma_start = LOADADDR(.slice16_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice17_lma_start = LOADADDR(.slice17_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice18_lma_start = LOADADDR(.slice18_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice19_lma_start = LOADADDR(.slice19_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice20_lma_start = LOADADDR(.slice20_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice21_lma_start = LOADADDR(.slice21_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice22_lma_start = LOADADDR(.slice22_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice23_lma_start = LOADADDR(.slice23_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice24_lma_start = LOADADDR(.slice24_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice25_lma_start = LOADADDR(.slice25_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice26_lma_start = LOADADDR(.slice26_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice27_lma_start = LOADADDR(.slice27_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice28_lma_start = LOADADDR(.slice28_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice29_lma_start = LOADADDR(.slice29_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice30_lma_start = LOADADDR(.slice30_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice31_lma_start = LOADADDR(.slice31_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice32_lma_start = LOADADDR(.slice32_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice33_lma_start = LOADADDR(.slice33_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice34_lma_start = LOADADDR(.slice34_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice35_lma_start = LOADADDR(.slice35_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice36_lma_start = LOADADDR(.slice36_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice37_lma_start = LOADADDR(.slice37_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice38_lma_start = LOADADDR(.slice38_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice39_lma_start = LOADADDR(.slice39_rodata);
/* LOADADDR already includes the FLASH origin and section offset. */
__slice40_lma_start = LOADADDR(.slice40_rodata);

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
