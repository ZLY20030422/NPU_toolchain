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
/* 2. Overlay 区 (Slice-specific rodata) 保持不变 */
/* ========================================================================= */
    . = 0x00004000;
    __rodata_a_lma_start__ = .;

    OVERLAY 0x20010000 : AT (__rodata_a_lma_start__)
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
		.slice5_rodata { 
			KEEP(*(.heap_vars_a))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice5.rodata))
		}
		.slice7_rodata { 
			KEEP(*(.heap_vars_a))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice7.rodata))
		}
		.slice9_rodata { 
			KEEP(*(.heap_vars_a))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice9.rodata))
		}
    } > ram_a

    . = ALIGN(4);
    __rodata_a_lma_end__ = .;


    . = 0x00020000;
    __rodata_b_lma_start__ = .;

    OVERLAY 0x20020000 : AT (__rodata_b_lma_start__)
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
		.slice6_rodata { 
			KEEP(*(.heap_vars_b))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice6.rodata))
		}
		.slice8_rodata { 
			KEEP(*(.heap_vars_b))
			KEEP(*(.rodata .rodata.* .gnu.linkonce.r.*))
			KEEP(*(.eh_frame_hdr .eh_frame_entry .eh_frame_entry.*))
			KEEP(*(.eh_frame .eh_frame.*))
			KEEP(*(.data .data.* .gnu.linkonce.d.*))
			KEEP(*(.dynsbss))
			KEEP(*(.sbss .sbss.* .gnu.linkonce.sb.*))
			KEEP(*(.scommon))
			KEEP(*(.slice6.rodata))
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

/* ========================================================================= */
/* 5. DMA Weight Addr */
/* ========================================================================= */

NPU_FLASH_BASE = 0x00040000;

__slice1_lma_start = LOADADDR(.slice1_rodata) + NPU_FLASH_BASE;
__slice2_lma_start = LOADADDR(.slice2_rodata) + NPU_FLASH_BASE;
__slice3_lma_start = LOADADDR(.slice3_rodata) + NPU_FLASH_BASE;
__slice4_lma_start = LOADADDR(.slice4_rodata) + NPU_FLASH_BASE;
__slice5_lma_start = LOADADDR(.slice5_rodata) + NPU_FLASH_BASE;
__slice6_lma_start = LOADADDR(.slice6_rodata) + NPU_FLASH_BASE;
__slice7_lma_start = LOADADDR(.slice7_rodata) + NPU_FLASH_BASE;
__slice8_lma_start = LOADADDR(.slice8_rodata) + NPU_FLASH_BASE;
__slice9_lma_start = LOADADDR(.slice9_rodata) + NPU_FLASH_BASE;

__slice1_vma_start = ADDR(.slice1_rodata);
__slice2_vma_start = ADDR(.slice2_rodata);
__slice3_vma_start = ADDR(.slice3_rodata);
__slice4_vma_start = ADDR(.slice4_rodata);
__slice5_vma_start = ADDR(.slice5_rodata);
__slice6_vma_start = ADDR(.slice6_rodata);
__slice7_vma_start = ADDR(.slice7_rodata);
__slice8_vma_start = ADDR(.slice8_rodata);
__slice9_vma_start = ADDR(.slice9_rodata);

__slice1_size = SIZEOF(.slice1_rodata);
__slice2_size = SIZEOF(.slice2_rodata);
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