/*
 * RV 模型切片双覆盖运行链接脚本 (dual_overlay.ld)
 * Slice 数量: 4
 * VMA 0x20010000 (ram_a): Slice 1, 3
 * VMA 0x20020000 (ram_b): Slice 2, 4
 * 全局变量在每个slice的LMA中都有副本
 */

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    rom (x!raiw)  : ORIGIN = 0x00000000, LENGTH = 16k
    FLASH         : ORIGIN = 0x00004000, LENGTH = 240k  /* 增大以容纳4份全局变量副本 */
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
	. = 0x4000;
/* ========================================================================= */
/* 2. Overlay 区 - 奇数切片组 (Slice 1, 3) */
/* ========================================================================= */

    __rodata_a_lma_start__ = .;

    OVERLAY 0x20010000 : AT (__rodata_a_lma_start__)
    {
        .slice1_bundle { 
			/* 通用只读数据 */
            KEEP(*(.heap_vars_a))
            KEEP(*(.heap_vars_b))
            KEEP(*(.data .data.* .gnu.linkonce.d.*))
            KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
            KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
            KEEP(*(.eh_frame .eh_frame.*))
            KEEP(*(.dynsbss))
            KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
            KEEP(*(.scommon))
            KEEP(*(.bss .bss.* .gnu.linkonce.b.*))
            KEEP(*(COMMON))

            /* Slice 1 特定的只读数据 */
            KEEP(*(.slice1.rodata))
        }
        
        .slice3_bundle { 
			/* 通用只读数据 */
            KEEP(*(.heap_vars_a))
            KEEP(*(.data .data.* .gnu.linkonce.d.*))
            KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
            KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
            KEEP(*(.eh_frame .eh_frame.*))
            KEEP(*(.dynsbss))
            KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
            KEEP(*(.scommon))
            KEEP(*(.bss .bss.* .gnu.linkonce.b.*))
            KEEP(*(COMMON))

            /* Slice 3 特定的只读数据 */
            KEEP(*(.slice3.rodata))
        }
    } > ram_a

    . = ALIGN(4);
    __rodata_a_lma_end__ = .;

/* ========================================================================= */
/* 3. Overlay 区 - 偶数切片组 (Slice 2, 4) */
/* ========================================================================= */

    __rodata_b_lma_start__ = .;

    OVERLAY 0x20020000 : AT (__rodata_b_lma_start__)
    {
        .slice2_bundle { 
            KEEP(*(.heap_vars_b))
            KEEP(*(.data .data.* .gnu.linkonce.d.*))
            KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
            KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
            KEEP(*(.eh_frame .eh_frame.*))
            KEEP(*(.dynsbss))
            KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
            KEEP(*(.scommon))
            KEEP(*(.bss .bss.* .gnu.linkonce.b.*))
            KEEP(*(COMMON))

            /* Slice 2 特定的只读数据 */
            KEEP(*(.slice2.rodata))
        }
        
        .slice4_bundle { 
            KEEP(*(.heap_vars_b))
            KEEP(*(.data .data.* .gnu.linkonce.d.*))
            KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
            KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
            KEEP(*(.eh_frame .eh_frame.*))
            KEEP(*(.dynsbss))
            KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
            KEEP(*(.scommon))
            KEEP(*(.bss .bss.* .gnu.linkonce.b.*))
            KEEP(*(COMMON))

            /* Slice 4 特定的只读数据 */
            KEEP(*(.slice4.rodata))
        }
    } > ram_b

    . = ALIGN(4);
    __rodata_b_lma_end__ = .;

/* ========================================================================= */
/* 4. 导出符号供运行时使用 */
/* ========================================================================= */


/* ========================================================================= */
/* 5. 其他杂项段 (.comment) */
/* ========================================================================= */
    .comment : { *(.comment) } > ram

/* ========================================================================= */
/* 6. Stack pointer & cleanup */
/* ========================================================================= */
    linker_stack_start = 0x2001FFFC;

    /DISCARD/ :
    { *(.note.GNU-stack) *(.gnu_debuglink) *(.gnu.lto_*) *(.riscv.attributes) }

} /* end of SECTIONS */