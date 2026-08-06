/* Comments here */
OUTPUT_ARCH("riscv")

/* Entry point */
ENTRY(_start)

/* Memory Layout */
MEMORY
{
	rom (x!raiw)  : ORIGIN = 0x2000C000, LENGTH = 16k
	ram_a (rw!xai): ORIGIN = 0x20010000, LENGTH = 32k
	ram_b (rw!xai): ORIGIN = 0x20018000, LENGTH = 32k
	stack (rw!xai): ORIGIN = 0x20020000, LENGTH = 32k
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
	__text_end__ = .;

	.rodata :
	{
		__rodata_start__ = .;
		*(.rodata .rodata.* .gnu.linkonce.r.*)    
		. = ALIGN(4);
		__rodata_end__ = .;
	} > ram_a


	.data :
	{
		__data_start__ = .;
		*(.data .data.* .gnu.linkonce.d.*)    
		. = ALIGN(4);
		__data_end__ = .;
	} > ram_a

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
