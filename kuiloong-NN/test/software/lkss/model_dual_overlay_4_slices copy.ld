/*
 * 最终修正版 RV 模型切片双覆盖运行链接脚本 (dual_overlay.ld)
 * Slice 数量: 4
 * VMA 0x20010000 (ram_a): Slice 1, 3
 * VMA 0x20020000 (ram_b): Slice 2, 4
 */
OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    rom (x!raiw) : ORIGIN = 0x00000000, LENGTH = 16k
	/* flash pre stroe */
	FLASH : ORIGIN = 0x00004000, LENGTH = 64k
    /* Slice 1, 3, ... 的共享数据区 A (64K) */
    ram_a (rw!xai) : ORIGIN = 0x20010000, LENGTH = 64k
    /* Slice 2, 4, ... 的共享数据区 B (64K) */
    ram_b (rw!xai) : ORIGIN = 0x20020000, LENGTH = 64k
    /* 剩余的 RAM 用于栈、堆和 .data/.bss 等 */
    ram (rw!xai) : ORIGIN = 0x20030000, LENGTH = 64k
}

SECTIONS
{
    /* ========================================================================= */
    /* 1. 指令区 (.text) - 放在 rom 中 */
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
    /* 2. 共享只读数据区 - 组 A (奇数 Slice) */
    /* VMA: 0x20010000 (ram_a) */
    /* ========================================================================= */

    __rodata_a_lma_start__ = .;

    OVERLAY 0x20010000 : AT (0x00004000)
    {
        /* Slice 1 的数据 (VMA: 0x20010000) */
        .slice1_rodata
        {
            *(.slice1.rodata)
        }
        /* Slice 3 的数据 (VMA: 0x20010000) */
        .slice3_rodata
        {
            *(.slice3.rodata)
        }

    } > ram_a

    . = ALIGN(4);
    __rodata_a_lma_end__ = .;

    /* ========================================================================= */
    /* 3. 共享只读数据区 - 组 B (偶数 Slice) */
    /* VMA: 0x20020000 (ram_b) */
    /* ========================================================================= */
    
    __rodata_b_lma_start__ = .; /* 组 B 的 LMA 紧随组 A 的 LMA 之后 */

    OVERLAY 0x20020000 : AT (0x00014000)
    {

        /* Slice 2 的数据 (VMA: 0x20020000) */
        .slice2_rodata
        {
            *(.slice2.rodata)
        }

        /* Slice 4 的数据 (VMA: 0x20020000) */
        .slice4_rodata
        {
            *(.slice4.rodata)
        }

    } > ram_b

    . = ALIGN(4);
    __rodata_b_lma_end__ = .;



    __rodata_start__ = .;
	.rodata :
	{
		*(.rodata .rodata.* .gnu.linkonce.r.*)    
	} > ram
	. = ALIGN(4);
	__rodata_end__ = .;

	.eh_frame_hdr   : 
	{ *(.eh_frame_hdr) *(.eh_frame_entry .eh_frame_entry.*) } > ram

	.eh_frame       : ONLY_IF_RO 
	{ KEEP (*(.eh_frame)) *(.eh_frame.*) } > ram

	.eh_frame       : ONLY_IF_RW 
	{ KEEP (*(.eh_frame)) *(.eh_frame.*) } > ram

	__data_start__ = .;
	.data :
	{
		*(.data .data.* .gnu.linkonce.d.*)    
	} > ram
	. = ALIGN(4);
	__data_end__ = .;

	__bss_start__ = .;
	.sbss           :
	{
		*(.dynsbss)
		*(.sbss .sbss.* .gnu.linkonce.sb.*)
		*(.scommon)
	} > ram
	.bss            :
	{
	*(.dynbss)
	*(.bss .bss.* .gnu.linkonce.b.*)
	*(COMMON)
	. = ALIGN(. != 0 ? 32 / 8 : 1);
	} > ram
	. = ALIGN(32 / 8);
	. = SEGMENT_START("ldata-segment", .);
	. = ALIGN(32 / 8);
	__bss_end__ = .;

	.comment	 : 
	{ *(.comment)} > ram


    /* Set Stack after code & data in ram_rest */
    linker_stack_start = 0x2001FFFC;

    /DISCARD/ : { *(.note.GNU-stack) *(.gnu_debuglink) *(.gnu.lto_*) *(.riscv.attributes)}
}
