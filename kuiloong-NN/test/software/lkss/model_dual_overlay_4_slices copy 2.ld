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
	FLASH         : ORIGIN = 0x00004000, LENGTH = 64k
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
/* 2. Overlay 区 (Slice-specific rodata) 保持不变 */
/* ========================================================================= */

    __rodata_a_lma_start__ = .;

    OVERLAY 0x20010000 : AT (0x00004000)
    {
        .slice1_rodata { 
			KEEP(*(.heap_vars_a))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice1.rodata))
		}
        .slice3_rodata { 
			KEEP(*(.heap_vars_a))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice3.rodata))
		}
    } > ram_a

    . = ALIGN(4);
    __rodata_a_lma_end__ = .;

    __rodata_b_lma_start__ = .;

    OVERLAY 0x20020000 : AT (0x00014000)
    {
        .slice2_rodata { 
			KEEP(*(.heap_vars_b))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice2.rodata))
		}
        .slice4_rodata { 
			KEEP(*(.heap_vars_b))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice4.rodata))
		}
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

/DISCARD/ :
{ *(.note.GNU-stack) *(.gnu_debuglink) *(.gnu.lto_*) *(.riscv.attributes) }

} /* end of SECTIONS */