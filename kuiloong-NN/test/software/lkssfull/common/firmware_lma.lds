/* Comments here */
OUTPUT_ARCH("riscv")

/* Entry point */
ENTRY(_start)

/* Memory Layout */
MEMORY
{
	/* LMA region - where code/data is loaded from flash */
	flash (rx)    : ORIGIN = 0x00000000, LENGTH = 112k
	
	/* VMA regions - where code/data runs in memory */
	rom (x!raiw)  : ORIGIN = 0x2000C000, LENGTH = 16k
	ram_a (rw!xai): ORIGIN = 0x20010000, LENGTH = 32k
	ram_b (rw!xai): ORIGIN = 0x20018000, LENGTH = 32k
	stack (rw!xai): ORIGIN = 0x20020000, LENGTH = 32k
}

SECTIONS
{
	/* Ins Section */
	__text_start__ = 0x2000C000;
	.text : AT(0x00000000)
	{
		KEEP(*(.start))
		*(.text*)
		. = ALIGN(4);
	} > rom
	__text_end__ = .;
	__text_lma_start__ = 0x00000000;
	__text_lma_end__ = 0x00004000; /* Fixed 16KB in LMA */

	/* Data A Section */
	.rodata : AT(0x00004000)
	{
		__rodata_start__ = .;
		*(.rodata .rodata.* .gnu.linkonce.r.*)    
		. = ALIGN(4);
		__rodata_end__ = .;
	} > ram_a
	__rodata_lma_start__ = 0x00004000;
	__rodata_lma_end__ = 0x00008000; /* Fixed 16KB in LMA */

	/* Data B Section */
	.data : AT(0x00008000)
	{
		__data_start__ = .;
		*(.data .data.* .gnu.linkonce.d.*)    
		. = ALIGN(4);
		__data_end__ = .;
	} > ram_a
	__data_lma_start__ = 0x00008000;
	__data_lma_end__ = 0x0000C000; /* Fixed 16KB in LMA */

	/* No Use */
	.sbss           :
	{
		__bss_start__ = .;
		*(.dynsbss)
		*(.sbss .sbss.* .gnu.linkonce.sb.*)
		*(.scommon)
	} > ram_b
	.bss            :
	{
		*(.dynbss)
		*(.bss .bss.* .gnu.linkonce.b.*)
		*(COMMON)
		. = ALIGN(. != 0 ? 32 / 8 : 1);
		. = ALIGN(32 / 8);
		__bss_end__ = .;
	} > ram_b
	.comment	 : 
	{ 
		*(.comment)
	} > ram_b

	/* Set Heap after code & data */
	heap_stack_end = 0x20020000;
	heap_stack_start = 0x20026FFF;

	/* Set Stack after code & data */
	linker_stack_end = 0x20027000;
	linker_stack_start = 0x20027FFC;
	
	/* Set DISCARD Section */
	/DISCARD/ : { *(.eh_frame*) }
	/DISCARD/ : { *(.note.GNU-stack) *(.gnu_debuglink) *(.gnu.lto_*) *(.riscv.attributes)}
}
