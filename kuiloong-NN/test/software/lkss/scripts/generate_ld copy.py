import sys

def generate_correct_dual_overlay_script(num_slices):
    """
    根据 Slice 数量生成包含双 OVERLAY 机制的链接脚本内容。
    Slice 1, 3, ... -> 0x20010000 (ram_a)
    Slice 2, 4, ... -> 0x20020000 (ram_b)
    """
    if num_slices < 1:
        print("Slice 数量必须大于 0。", file=sys.stderr)
        return ""

    odd_slices = [i for i in range(1, num_slices + 1) if i % 2 != 0]
    even_slices = [i for i in range(1, num_slices + 1) if i % 2 == 0]

    # 使用 Python 的多行字符串定义模板，并手动拼接需要动态生成的部分。
    # 这样可以避免复杂的双大括号转义问题，直接输出正确语法。
    script_parts = []
    
    header = f"""/*
 * 最终修正版 RV 模型切片双覆盖运行链接脚本 (dual_overlay.ld)
 * Slice 数量: {num_slices}
 * VMA 0x20010000 (ram_a): Slice {", ".join(map(str, odd_slices))}
 * VMA 0x20020000 (ram_b): Slice {", ".join(map(str, even_slices))}
 */
OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{{
    rom (x!raiw) : ORIGIN = 0x00000000, LENGTH = 16k
    /* Slice 1, 3, ... 的共享数据区 A (16K) */
    ram_a (rw!xai) : ORIGIN = 0x20010000, LENGTH = 64k
    /* Slice 2, 4, ... 的共享数据区 B (16K) */
    ram_b (rw!xai) : ORIGIN = 0x20020000, LENGTH = 64k
    /* 剩余的 RAM 用于栈、堆和 .data/.bss 等 */
    ram_rest (rw!xai) : ORIGIN = 0x20030000, LENGTH = 64k
}}

SECTIONS
{{
    /* ========================================================================= */
    /* 1. 指令区 (.text) - 放在 rom 中 */
    /* ========================================================================= */
    . = 0x00000000;
    __text_start__ = .;
    .text :
    {{
        *(.setup_asm_section)
        *(.setup_c_section)
        . = 0x00000400;
        KEEP(*(.start))
        *(.text*)
    }} > rom
    . = ALIGN(4);

    /* ========================================================================= */
    /* 2. 共享只读数据区 - 组 A (奇数 Slice) */
    /* VMA: 0x20010000 (ram_a) */
    /* ========================================================================= */
    __rodata_a_lma_start__ = .;

    OVERLAY A : AT ( __rodata_a_lma_start__ )
    {{
    
"""
    script_parts.append(header.replace('{{', '{').replace('}}', '}')) # 修正静态部分的大括号

    # --- 动态部分：组 A (奇数 Slice) ---
    for i in odd_slices:
        slice_section = f"""
        /* Slice {i} 的数据 (VMA: 0x20010000) */
        .slice{i}_rodata
        {{
            __slice{i}_rodata_start__ = .;
            *(slice{i}.*)
            *(.rodata .rodata.* .gnu.linkonce.r.*)
            *(.eh_frame_hdr) *(.eh_frame_entry .eh_frame_entry.*)
            KEEP (*(.eh_frame)) *(.eh_frame.*)
            *(.data .data.* .gnu.linkonce.d.*)
            *(.dynsbss)
            *(.sbss .sbss.* .gnu.linkonce.sb.*)
            *(.scommon)
            *(.dynbss)
            *(.bss .bss.* .gnu.linkonce.b.*)
            *(COMMON)
            *(.comment)
        }}
"""
        script_parts.append(slice_section.replace('{{', '{').replace('}}', '}'))


    # --- 静态部分：组 B 开始 ---
    middle = f"""
    }} > ram_a

    . = ALIGN(4);
    __rodata_a_lma_end__ = .;
    __rodata_b_lma_start__ = .; /* 组 B 的 LMA 紧随组 A 的 LMA 之后 */

    /* ========================================================================= */
    /* 3. 共享只读数据区 - 组 B (偶数 Slice) */
    /* VMA: 0x20020000 (ram_b) */
    /* ========================================================================= */
    OVERLAY B : AT ( __rodata_b_lma_start__ )
    {{
"""
    script_parts.append(middle.replace('{{', '{').replace('}}', '}'))

    # --- 动态部分：组 B (偶数 Slice) ---
    for i in even_slices:
        slice_section = f"""
        /* Slice {i} 的数据 (VMA: 0x20020000) */
        .slice{i}_rodata
        {{
            __slice{i}_rodata_start__ = .;
            *(slice{i}.*)
            *(.rodata .rodata.* .gnu.linkonce.r.*)
            *(.eh_frame_hdr) *(.eh_frame_entry .eh_frame_entry.*)
            KEEP (*(.eh_frame)) *(.eh_frame.*)
            *(.data .data.* .gnu.linkonce.d.*)
            *(.dynsbss)
            *(.sbss .sbss.* .gnu.linkonce.sb.*)
            *(.scommon)
            *(.dynbss)
            *(.bss .bss.* .gnu.linkonce.b.*)
            *(COMMON)
            *(.comment)
        }}
"""
        script_parts.append(slice_section.replace('{{', '{').replace('}}', '}'))


    # --- 静态部分：结尾部分 ---
    footer = f"""
    }} > ram_b

    . = ALIGN(4);
    __rodata_b_lma_end__ = .;

    /* ========================================================================= */
    /* 4. 读写数据区 (.data, .bss, etc.) - 放在 ram_rest (0x20030000) 中 */
    /* ========================================================================= */
    . = 0x20030000;
    . = ALIGN(4);

    __data_start__ = .;
    .data : AT (__rodata_b_lma_end__) /* .data 的 LMA 紧随所有 Slice 数据的 LMA 之后 */
    {{
        *(.data .data.* .gnu.linkonce.d.*)
    }} > ram_rest
    . = ALIGN(4);
    __data_end__ = .;
    __data_lma_end__ = LOADADDR(.data) + SIZEOF(.data);


    .eh_frame_hdr : AT(__data_lma_end__)
    {{ *(.eh_frame_hdr) *(.eh_frame_entry .eh_frame_entry.*) }} > ram_rest

    .eh_frame   : ONLY_IF_RO AT(LOADADDR(.eh_frame_hdr) + SIZEOF(.eh_frame_hdr))
    {{ KEEP (*(.eh_frame)) *(.eh_frame.*) }} > ram_rest

    .eh_frame   : ONLY_IF_RW AT(LOADADDR(.eh_frame_hdr) + SIZEOF(.eh_frame_hdr))
    {{ KEEP (*(.eh_frame)) *(.eh_frame.*) }} > ram_rest

    __bss_start__ = .;
    .sbss     :
    {{
        *(.dynsbss)
        *(.sbss .sbss.* .gnu.linkonce.sb.*)
        *(.scommon)
    }} > ram_rest
    .bss      :
    {{
    *(.dynbss)
    *(.bss .bss.* .gnu.linkonce.b.*)
    *(COMMON)
    . = ALIGN(. != 0 ? 32 / 8 : 1);
    }} > ram_rest
    . = ALIGN(32 / 8);
    . = SEGMENT_START("ldata-segment", .);
    . = ALIGN(32 / 8);
    __bss_end__ = .;

    .comment	 :
    {{ *(.comment)}} > ram_rest

    /* Set Stack after code & data in ram_rest */
    linker_stack_start = 0x2003FFFC;

    /DISCARD/ : {{ *(.note.GNU-stack) *(.gnu_debuglink) *(.gnu.lto_*) *(.riscv.attributes)}}
}}
"""
    script_parts.append(footer.replace('{{', '{').replace('}}', '}'))

    return "".join(script_parts)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python generate_correct_dual_overlay.py <slice_count>")
        sys.exit(1)

    try:
        num_slices = int(sys.argv[1])
        if num_slices < 1:
             raise ValueError
    except ValueError:
        print("Slice 数量必须是大于等于 1 的整数。", file=sys.stderr)
        sys.exit(1)

    script_content = generate_correct_dual_overlay_script(num_slices)
    if script_content:
        output_filename = f"model_dual_overlay_{num_slices}_slices.ld"
        with open(output_filename, "w") as f:
            f.write(script_content)
        
        odd_slices = [i for i in range(1, num_slices + 1) if i % 2 != 0]
        even_slices = [i for i in range(1, num_slices + 1) if i % 2 == 0]

        print(f"✅ 成功生成链接脚本: {output_filename}")
        print("--- 运行时内存分配总结 ---")
        print(f"奇数 Slice ({', '.join(map(str, odd_slices))}): 共享 VMA **0x20010000**")
        print(f"偶数 Slice ({', '.join(map(str, even_slices))}): 共享 VMA **0x20020000**")
        print("\n您现在应该可以成功链接您的模型，解决地址固化问题。")