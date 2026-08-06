/*
refer to https://github.com/hubbsvtgc/LearnRISC-V/blob/609cee346609f14d2f74aea823dd1655e3cd4300/tools/hifive1-revb-rom.lscript#L15
*/

/* Comments here */
OUTPUT_ARCH("riscv")

/* Entry point */
ENTRY(_start)

/* Memory Layout */
MEMORY
{
	rom (x!raiw) : ORIGIN = 0x00000000, LENGTH = 32k
	ram (rw!xai) : ORIGIN = 0x20000000, LENGTH = 4096k
}

SECTIONS
{
	. = 0x00000000;
	__text_start__ = .;
	.text :
	{
		KEEP(*(.start))
		*(.text*)
	} > rom
	. = ALIGN(4);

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

	/* Runtime regions required by the current First-Fit allocator. */
	linker_system_start = ORIGIN(ram);
	linker_system_end = __bss_end__;
	linker_heap_start = ALIGN(__bss_end__, 16);
	/* SAU instructions carry only a 20-bit SRAM offset and reconstruct
	 * addresses from 0x20000000. Keep accelerator-visible allocations in
	 * 0x20000000-0x200FFFFF instead of the top of the 4 MiB CPU SRAM. */
	linker_heap_end = 0x200EFFFF;
	linker_stack_end = 0x200F0000;

	.comment	 : 
	{ *(.comment)} > ram

	/* Set Stack after code & data */
	/* RISC-V ABI and the 128-bit accelerator ports both require 16-byte
	 * alignment. The stack grows downward from this high address. */
	linker_stack_start = 0x200FFFF0;

	/DISCARD/ : { *(.note.GNU-stack) *(.gnu_debuglink) *(.gnu.lto_*) *(.riscv.attributes)}
}
