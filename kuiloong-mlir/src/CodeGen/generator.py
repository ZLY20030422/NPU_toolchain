#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
代码生成器模块
包含 DAGBatchCodeGenerator 和 BatchCodeGenerator 类
"""

import os
import json
import re
from typing import List, Dict
from jinja2 import Environment


class BatchCodeGenerator:
    """批处理代码生成器 - 使用Jinja2模板引擎"""

    MEMORY_PROFILES = {
        'legacy': {
            'rom_origin': '0x00000000',
            'rom_physical_origin': '0x20000000',
            'rom_length': '20k',
            'flash_origin': '0x00005000',
            'flash_length': '236k',
            'ram_origin': '0x2000D000',
            'ram_length': '44k',
            'ram_a_origin': '0x20018000',
            'ram_a_length': '32k',
            'ram_a_comment_end': '0x2001FFFF',
            'ram_b_origin': '0x20020000',
            'ram_b_length': '32k',
            'ram_b_comment_end': '0x2002FFFF',
            'heap_start': '0x2000F000',
            'heap_end': '0x20016FFF',
            'stack_start': '0x20017000',
            'stack_end': '0x20017FFC',
        },
        'fix': {
            'rom_origin': '0x00040000',
            'rom_physical_origin': '0x00040000',
            'rom_length': '24k',
            'flash_origin': '0x00046000',
            'flash_length': '200k',
            'ram_origin': '0x2000E000',
            'ram_length': '56k',
            'ram_a_origin': '0x2001C000',
            'ram_a_length': '24k',
            'ram_a_comment_end': '0x20022000',
            'ram_b_origin': '0x20022000',
            'ram_b_length': '24k',
            'ram_b_comment_end': '0x20028000',
            'heap_start': 'ALIGN(ADDR(.bss) + SIZEOF(.bss), 16)',
            'heap_end': '0x2001AFFF',
            'stack_start': '0x2001B000',
            'stack_end': '0x2001BFFC',
        },
    }
    MEMORY_CONFIG = MEMORY_PROFILES['legacy']

    @classmethod
    def _select_memory_config(cls) -> Dict:
        profile = os.environ.get('KUILOONG_MEM_PROFILE', 'legacy').strip().lower()
        aliases = {
            '': 'legacy',
            'default': 'legacy',
            'legacy': 'legacy',
            'fix': 'fix',
            'heap32k': 'fix',
            'expanded': 'fix',
        }
        profile_key = aliases.get(profile)
        if profile_key is None:
            valid = ', '.join(sorted(k for k in aliases if k))
            raise ValueError(f"Unsupported KUILOONG_MEM_PROFILE={profile!r}; expected one of: {valid}")
        return cls.MEMORY_PROFILES[profile_key]
    
    # HPP模板
    HPP_TEMPLATE = """// kuiloong.hpp - 批处理版本
#ifndef KUILOONG_HPP
#define KUILOONG_HPP

#include "stdint.h"

#ifdef __cplusplus
extern "C" {
#endif

{% for slice in slices_info %}
// ===== {{ slice.slice_name.upper() }} =====
{% for i in range(slice.inputs|length) %}
// {{ slice.slice_name }} 输入{{ i }}: {{ slice.inputs[i].name }}
//   原始维度: {{ slice.inputs[i].shape|join(' x ') }} (大小: {{ slice.inputs[i].size }})
//   对齐维度: {{ slice.inputs[i].aligned_shape|join(' x ') }} (大小: {{ slice.inputs[i].aligned_size }})
{% endfor %}
{% for i in range(slice.outputs|length) %}
// {{ slice.slice_name }} 输出{{ i }}: {{ slice.outputs[i].name }}
//   原始维度: {{ slice.outputs[i].shape|join(' x ') }} (大小: {{ slice.outputs[i].size }})
//   对齐维度: {{ slice.outputs[i].aligned_shape|join(' x ') }} (大小: {{ slice.outputs[i].aligned_size }})
{% endfor %}
{{ 'int8_t**' if slice.num_outputs > 1 else 'int8_t*' }} {{ slice.function_name }}({% for i in range(slice.num_inputs) %}int8_t* input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});

{% endfor %}
// ===== MAIN GRAPH =====
// 主推理函数 - 串联所有slice执行
// 输入: 基于第一个slice的输入
// 输出: 基于最后一个slice的输出
{{ 'int8_t**' if last_slice.num_outputs > 1 else 'int8_t*' }} main_graph({% for i in range(first_slice.num_inputs) %}int8_t* input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});

#ifdef __cplusplus
}
#endif

#endif // KUILOONG_HPP
"""

    # MAIN_GRAPH_CPP模板 - 只包含main_graph函数
    MAIN_GRAPH_CPP_TEMPLATE = """// main_graph.cpp - 批处理版本（乒乓计算优化）
#include "kuiloong.hpp"

// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"
#include "dma/memcpy.hpp"

#define Printf printf_

{% for i in range(1, num_slices + 1) %}
extern uint8_t __slice{{ i }}_lma_start[];
extern uint8_t __slice{{ i }}_vma_start[];
extern uint8_t __slice{{ i }}_size[];
{% endfor %}

{{ 'int8_t**' if last_slice.num_outputs > 1 else 'int8_t*' }} main_graph({% for i in range(first_slice.num_inputs) %}int8_t* input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %})
{
	ACENN_DEBUG_LITE_CODE(1, {{ num_slices }}, "main_graph() started - batch processing with ping-pong buffers");
	
	// 乒乓缓冲区定义（用于全局区数据加载）
	int8_t *ping_buffer = nullptr;
	int8_t *pong_buffer = nullptr;
	int current_buffer = 0; // 0=ping, 1=pong
	
	// 中间结果缓冲区
{% for slice in slices_info %}
	{{ 'int8_t**' if slice.num_outputs > 1 else 'int8_t*' }} {{ slice.slice_name }}_output{{ 's' if slice.num_outputs > 1 else '' }} = nullptr;
{% endfor %}

	// ===== Step 1: 执行第一个slice =====
	ACENN_DEBUG_LITE_CODE(2, 1, "Executing slice%d...", 1);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice1_lma_start,
		(uint32_t)(uintptr_t)__slice1_vma_start,
		(uint32_t)(uintptr_t)__slice1_size
	);
	{{ slices_info[0].slice_name }}_output{{ 's' if slices_info[0].num_outputs > 1 else '' }} = {{ slices_info[0].function_name }}({% for i in range(first_slice.num_inputs) %}input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});
{% if num_slices > 1 %}

	// ===== Step 2: DMA加载第二个slice的全局区到ping缓冲区 =====
	// TODO: 根据实际全局区大小分配和加载
	// ping_buffer = (int8_t *)malloc(GLOBAL_SIZE * sizeof(int8_t));
	// dma_load_global_data(ping_buffer, slice2_global_addr, GLOBAL_SIZE);
	
	// ===== Step 3: 乒乓计算处理剩余slices =====
{% for i in range(1, num_slices) %}
	
	// ----- 执行 {{ slices_info[i].slice_name }} -----
	ACENN_DEBUG_LITE_CODE(2, {{ i + 1 }}, "Executing slice%d...", {{ i + 1 }});
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice{{ i + 1 }}_lma_start,
		(uint32_t)(uintptr_t)__slice{{ i + 1 }}_vma_start,
		(uint32_t)(uintptr_t)__slice{{ i + 1 }}_size
	);
	{{ slices_info[i].slice_name }}_output{{ 's' if slices_info[i].num_outputs > 1 else '' }} = {{ slices_info[i].function_name }}({{ slices_info[i-1].slice_name }}_output{{ 's[0]' if slices_info[i-1].num_outputs > 1 else '' }}{{ ', /* TODO: 额外输入 */' if slices_info[i].num_inputs > 1 else '' }});
{% if i < num_slices - 1 %}
	
	// 预加载 {{ slices_info[i+1].slice_name }} 的全局区到 {{ 'pong' if i % 2 == 0 else 'ping' }} 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data({{ 'pong' if i % 2 == 0 else 'ping' }}_buffer, {{ slices_info[i+1].slice_name }}_global_addr, GLOBAL_SIZE);
{% endif %}
{% endfor %}
{% endif %}

	// ===== Step 4: 返回最终结果 =====
	ACENN_DEBUG_LITE_CODE(4, {{ num_slices }}, "main_graph() completed!");
	
	return {{ slices_info[-1].slice_name }}_output{{ 's' if slices_info[-1].num_outputs > 1 else '' }};
}
"""

    # MAIN_CPP模板 - 只包含main函数
    MAIN_CPP_TEMPLATE = """
// main.cpp - 主程序入口
#include "kuiloong.hpp"
// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"

#define Printf printf_

void system_init() {
	// 初始化系统组件
	ACENN_DEBUG("System initialization...");
	DMA_Config dma_config;
	dma_config.src_addr = 0x00004000; // 示例源地址
	dma_config.dst_addr = 0x20040000; // 示例目的地址
	dma_config.transfer_count = 4000; // 示例传输大小
	dma_transfer_start(DMA_CH1, &dma_config);
}

int main()
{
	system_init();
	ACENN_DEBUG("Kuiloong sys started!");
	malloc_initial();
	ACENN_DEBUG("Allocating input buffers...");
{% for i in range(first_slice.inputs|length) %}
	
	// 输入{{ i }}: {{ first_slice.inputs[i].name }}
	// 原始维度: {{ first_slice.inputs[i].shape|join(' x ') }}, 原始大小: {{ first_slice.inputs[i].size }}
	// 对齐维度: {{ first_slice.inputs[i].aligned_shape|join(' x ') }}, 对齐大小: {{ first_slice.inputs[i].aligned_size }} (16字节对齐)
	ACENN_DEBUG("Allocate init over!");
	int8_t *input_{{ i }} = (int8_t *)malloc({{ first_slice.inputs[i].aligned_size }} * sizeof(int8_t));
	for(int j = 0; j < {{ first_slice.inputs[i].aligned_size }}; j++){
		input_{{ i }}[j] = (int8_t)(j % 256); // 测试数据填充
	}
{% endfor %}

	ACENN_DEBUG("Calling main_graph()...");
{% if last_slice.num_outputs == 1 %}
	int8_t *final_output = main_graph({% for i in range(first_slice.num_inputs) %}input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});
	
	// 输出结果验证
	ACENN_DEBUG("Final output received!");
	// TODO: 验证输出结果
	
	// 释放内存
	free(final_output);
{% else %}
	int8_t **final_outputs = main_graph({% for i in range(first_slice.num_inputs) %}input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});
	
	// 输出结果验证
	ACENN_DEBUG("Final outputs received!");
	// TODO: 验证输出结果
	
	// 释放内存
	for(int i = 0; i < {{ last_slice.num_outputs }}; i++){
		free(final_outputs[i]);
	}
	free(final_outputs);
{% endif %}
{% for i in range(first_slice.num_inputs) %}
	free(input_{{ i }});
{% endfor %}

	ACENN_DEBUG("kuiloongNN execution completed!");
	
    finish_npu();
}
"""

    # LDS链接脚本模板
    LDS_TEMPLATE = """
/*
 * RV 模型切片双覆盖运行链接脚本 (model_inference.lds)
 * 自动生成 - 由 generate_batch.py 生成
 * Slice 数量: {{ num_slices }}
 * VMA {{ mem.ram_a_origin }}-{{ mem.ram_a_comment_end }} (ram_a): 奇数 Slice (1, 3, 5, 7, ...)
 * VMA {{ mem.ram_b_origin }}-{{ mem.ram_b_comment_end }} (ram_b): 偶数 Slice (2, 4, 6, 8, ...)
 */
{% set last_odd_slice = namespace(n=1) %}
{% for i in range(1, num_slices + 1, 2) %}{% set last_odd_slice.n = i %}{% endfor %}
{% set last_even_slice = namespace(n=2) %}
{% for i in range(2, num_slices + 1, 2) %}{% set last_even_slice.n = i %}{% endfor %}

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    rom   : ORIGIN = {{ mem.rom_origin }}, LENGTH = {{ mem.rom_length }}
	FLASH : ORIGIN = {{ mem.flash_origin }}, LENGTH = {{ mem.flash_length }}
    ram   (rw!xai): ORIGIN = {{ mem.ram_origin }}, LENGTH = {{ mem.ram_length }}  /* 通用区 (heapvars/heap/stack) */
    ram_a (rw!xai): ORIGIN = {{ mem.ram_a_origin }}, LENGTH = {{ mem.ram_a_length }}  /* 奇数区 (Slice Share) */
    ram_b (rw!xai): ORIGIN = {{ mem.ram_b_origin }}, LENGTH = {{ mem.ram_b_length }}  /* 偶数区 (Slice Share) */
}

/* ROM uses the instruction SRAM address window selected by the active memory profile. */
__rom_physical_start__ = {{ mem.rom_physical_origin }};
__rom_physical_end__ = __rom_physical_start__ + LENGTH(rom);
ASSERT(__rom_physical_end__ <= ORIGIN(ram), "ROM physical range overlaps ram; move ram_origin or reduce rom_length")

SECTIONS
{
/* ========================================================================= */
/* 1. 指令区 (.text) */
/* ========================================================================= */
    . = 0x00000000;
    __text_start__ = .;
    .text : AT({{ mem.rom_origin }})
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

    .sbss (NOLOAD) :
    {
        __sbss_start__ = .;
        *(.dynsbss)
        *(.sbss .sbss.* .gnu.linkonce.sb.*)
        *(.scommon)
        . = ALIGN(4);
        __sbss_end__ = .;
    } > ram

    .bss (NOLOAD) :
    {
        __bss_start__ = .;
        *(.dynbss)
        *(.bss .bss.* .gnu.linkonce.b.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end__ = .;
    } > ram

	/* .sbss/.bss are NOLOAD; keep the common LMA chain on the FLASH image. */
	__common_lma_end__ = ALIGN(LOADADDR(.sdata) + SIZEOF(.sdata), 16);

/* ========================================================================= */
/* 3. Overlay 区 (Slice-specific rodata) - 紧接常规数据段之后 */
/* ========================================================================= */

    /* 使用实际切片大小串接 LMA，避免窗口不足导致重叠 */
    __rodata_a_lma_start__ = __common_lma_end__;

    /* ----------------------------- */
    /* A 区： overlay (奇数 Slice) */
    /* ----------------------------- */

    OVERLAY {{ mem.ram_a_origin }} : AT(__rodata_a_lma_start__)
    SUBALIGN(16)
    {
{% for i in range(1, num_slices + 1, 2) %}
        .slice{{ i }}_rodata { KEEP(*(.slice{{ i }}.rodata)) ; . = ALIGN(16);}
{% endfor %}
    } > ram_a

    __rodata_a_lma_end__ = ALIGN(__rodata_a_lma_start__
{% for i in range(1, num_slices + 1, 2) %}
        + SIZEOF(.slice{{ i }}_rodata)
{% endfor %}
        , 16);

    /* ----------------------------- */
    /* B 区： overlay (偶数 Slice) */
    /* ----------------------------- */

    __rodata_b_lma_start__ = __rodata_a_lma_end__;

    OVERLAY {{ mem.ram_b_origin }} : AT(__rodata_b_lma_start__)
    SUBALIGN(16)
    {
{% for i in range(2, num_slices + 1, 2) %}
        .slice{{ i }}_rodata { KEEP(*(.slice{{ i }}.rodata)) ; . = ALIGN(16);}
{% endfor %}
    } > ram_b

    __rodata_b_lma_end__ = ALIGN(__rodata_b_lma_start__
{% for i in range(2, num_slices + 1, 2) %}
        + SIZEOF(.slice{{ i }}_rodata)
{% endfor %}
        , 16);

/* ========================================================================= */
/* 4. 其他杂项段 (.comment) */
/* ========================================================================= */
.comment : { *(.comment) } > ram

/* ========================================================================= */
/* 5. 堆栈配置 (Heap & Stack) */
/* ========================================================================= */
/* 堆区：紧跟在 bss 之后 */
linker_heap_start = {{ mem.heap_start }};
linker_heap_end = {{ mem.heap_end }};

/* 栈区：位于 ram 区域末尾 */
linker_stack_start = {{ mem.stack_start }};
linker_stack_end = {{ mem.stack_end }};

/* ========================================================================= */
/* 6. DMA Weight Addr */
/* ========================================================================= */

NPU_FLASH_BASE = {{ mem.flash_origin }};

{% for i in range(1, num_slices + 1) %}
/* LOADADDR already includes the FLASH origin and section offset. */
__slice{{ i }}_lma_start = LOADADDR(.slice{{ i }}_rodata);
{% endfor %}

{% for i in range(1, num_slices + 1) %}
__slice{{ i }}_vma_start = ADDR(.slice{{ i }}_rodata);
{% endfor %}

{% for i in range(1, num_slices + 1) %}
__slice{{ i }}_size = SIZEOF(.slice{{ i }}_rodata);
{% endfor %}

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
"""
    
    def __init__(self, slices_info: List[Dict], output_dir: str = "test/batch"):
        self.slices_info = slices_info
        self.output_dir = output_dir
        self.num_slices = len(slices_info)
        self.memory_config = self._select_memory_config()
        
        # 创建Jinja2环境
        self.jinja_env = Environment(
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True
        )
        
        # 注册自定义过滤器
        self.jinja_env.filters['enumerate'] = enumerate
        self.jinja_env.filters['last'] = lambda x: x[-1]
        
    def _prepare_template_context(self):
        """准备模板上下文数据"""
        return {
            'slices_info': self.slices_info,
            'first_slice': self.slices_info[0],
            'last_slice': self.slices_info[-1],
            'num_slices': self.num_slices,
            'mem': self.memory_config,
            'range': range,
            'enumerate': enumerate
        }
    
    def generate_hpp_file(self, output_path: str = None):
        """生成批处理版本的kuiloong.hpp头文件"""
        if output_path is None:
            output_path = os.path.join(self.output_dir, "kuiloong.hpp")
        
        # 渲染模板
        template = self.jinja_env.from_string(self.HPP_TEMPLATE)
        context = self._prepare_template_context()
        hpp_content = template.render(**context)
        
        # 写入文件
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(hpp_content)
        
        print(f"✓ 已生成 {output_path}")
        return hpp_content
    
    def generate_main_graph_cpp_file(self, output_path: str = None):
        """生成批处理版本的main_graph.cpp文件"""
        if output_path is None:
            output_path = os.path.join(self.output_dir, "main_graph.cpp")
        
        # 渲染模板
        template = self.jinja_env.from_string(self.MAIN_GRAPH_CPP_TEMPLATE)
        context = self._prepare_template_context()
        cpp_content = template.render(**context)
        
        # 写入文件
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(cpp_content)
        
        print(f"✓ 已生成 {output_path}")
        return cpp_content
    
    def generate_main_cpp_file(self, output_path: str = None):
        """生成批处理版本的main.cpp文件"""
        if output_path is None:
            output_path = os.path.join(self.output_dir, "main.cpp")
        
        # 渲染模板
        template = self.jinja_env.from_string(self.MAIN_CPP_TEMPLATE)
        context = self._prepare_template_context()
        cpp_content = template.render(**context)
        
        # 写入文件
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(cpp_content)
        
        print(f"✓ 已生成 {output_path}")
        return cpp_content
    
    def generate_lds_file(self, output_path: str = None):
        """生成批处理版本的链接脚本文件 (model_inference.lds)"""
        if output_path is None:
            output_path = os.path.join(self.output_dir, "model_inference.lds")
        
        # 渲染模板
        template = self.jinja_env.from_string(self.LDS_TEMPLATE)
        context = self._prepare_template_context()
        lds_content = template.render(**context)
        
        # 写入文件
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(lds_content)
        
        print(f"✓ 已生成 {output_path}")
        return lds_content


class DAGBatchCodeGenerator(BatchCodeGenerator):
    """支持DAG分支结构的批处理代码生成器，继承自 BatchCodeGenerator"""
    
    # DAG版本的HPP模板
    KUILOONG_HPP_DAG_TEMPLATE = """// kuiloong.hpp - DAG批处理版本
// 自动生成 - 由 generate_batch.py 生成
// DAG节点数: {{ num_nodes }}

#ifndef KUILOONG_HPP
#define KUILOONG_HPP

#include "stdint.h"

#ifdef __cplusplus
extern "C" {
#endif

{% for node in dag_nodes %}
// ===== {{ node.slice_name.upper() }} ====={{ ' [ENTRY]' if node.is_entry else '' }}{{ ' [MERGE]' if node.is_merge else '' }}{{ ' [EXIT]' if node.is_exit else '' }}
// 输入: {{ node.inputs|join(', ') if node.inputs else '原始输入' }}
// 后继: {{ node.successors|join(', ') if node.successors else '最终输出' }}
{{ 'int8_t**' if node.num_outputs > 1 else 'int8_t*' }} main_{{ node.function_name }}({% for i in range(node.num_inputs) %}int8_t* input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});

{% endfor %}
// ===== MAIN GRAPH =====
// 主推理函数 - DAG执行
// 入口节点: {% for e in entry_nodes %}{{ e.slice_name }}{{ ', ' if not loop.last else '' }}{% endfor %}
// 出口节点: {{ exit_node.slice_name }}
{{ 'int8_t**' if exit_node.num_outputs > 1 else 'int8_t*' }} main_graph({% for i in range(total_inputs) %}int8_t* input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});

#ifdef __cplusplus
}
#endif

#endif // KUILOONG_HPP
"""

    # DAG版本的MAIN_GRAPH_CPP模板 - 支持分支结构
    MAIN_GRAPH_CPP_DAG_TEMPLATE = """// main_graph.cpp - DAG批处理版本（支持分支结构）
// 自动生成 - 由 generate_batch.py 生成
// DAG节点数: {{ num_nodes }}

#include "kuiloong.hpp"

// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"
#include "dma/memcpy.hpp"

{% for i in range(1, num_nodes + 1) %}
extern uint8_t __slice{{ i }}_lma_start[];
extern uint8_t __slice{{ i }}_vma_start[];
extern uint8_t __slice{{ i }}_size[];
{% endfor %}

#ifndef KUILOONG_VEU_MEMCPY_MIN_BYTES
#define KUILOONG_VEU_MEMCPY_MIN_BYTES 4096U
#endif

static void copy_i8_buffer(const int8_t* src, int8_t* dst, uint32_t bytes)
{
	if (src == nullptr || dst == nullptr || bytes == 0) {
		return;
	}

#ifndef KUILOONG_NO_VEU_MEMCPY
	uintptr_t src_addr = (uintptr_t)src;
	uintptr_t dst_addr = (uintptr_t)dst;
	if (bytes >= KUILOONG_VEU_MEMCPY_MIN_BYTES &&
		(bytes % 16U) == 0U &&
		(src_addr % 16U) == 0U &&
		(dst_addr % 16U) == 0U) {
		memcpy_veu((int8_t*)src, dst, (int)bytes);
	} else {
		memcpy_rv(dst, src, bytes);
	}
#else
	memcpy_rv(dst, src, bytes);
#endif
}

static int8_t* clone_i8_buffer(const int8_t* src, uint32_t bytes)
{
	int8_t* dst = (int8_t*)malloc(bytes);
	if (dst == nullptr) {
		ACENN_DEBUG_LITE_CODE(14, bytes, "clone_i8_buffer malloc failed, bytes=%u", bytes);
		return nullptr;
	}

	copy_i8_buffer(src, dst, bytes);

	return dst;
}

static void concat_copy_i8(int8_t* dst, uint32_t dst_offset, const int8_t* src, uint32_t bytes)
{
	if (dst == nullptr || src == nullptr) {
		ACENN_DEBUG_LITE_CODE(15, bytes, "concat_copy_i8 skipped, dst=%p, src=%p, bytes=%u", (void*)dst, (void*)src, bytes);
		return;
	}

	copy_i8_buffer(src, dst + dst_offset, bytes);
}

#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
static bool check_i8_output(const void* ptr, int id)
{
	if (ptr == nullptr) {
		ACENN_DEBUG_LITE_CODE(3, id, "slice%d returned nullptr, aborting main_graph", id);
		return false;
	}
	return true;
}
#define KUILOONG_CHECK_I8_OUTPUT(ptr, id) check_i8_output((ptr), (id))
#else
#define KUILOONG_CHECK_I8_OUTPUT(ptr, id) true
#endif

{% if reuse_helpers %}
extern "C" {
int8_t* Kui_Conv_To(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
					int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
					int16_t* bias, int32_t bias_len,
					int32_t stride, int32_t pad_H, int32_t pad_W,
					int16_t* scale, int32_t scale_n,
					int8_t* output);
{% for ext in reuse_externs %}
extern {{ ext.ctype }} {{ ext.name }}[];
{% endfor %}
}

{% for helper in reuse_helpers %}
static int8_t* {{ helper.name }}(int8_t* input_0, int8_t* output_0)
{
	return Kui_Conv_To({{ helper.call_args|join(', ') }}, output_0);
}

{% endfor %}
{% endif %}

{{ 'int8_t**' if exit_node.num_outputs > 1 else 'int8_t*' }} main_graph({% for i in range(total_inputs) %}int8_t* input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %})
{
	ACENN_DEBUG_LITE_CODE(1, {{ num_nodes }}, "main_graph() started - DAG execution with %d nodes", {{ num_nodes }});
	
	// 乒乓缓冲区定义（用于全局区数据加载）
	int8_t *ping_buffer = nullptr;
	int8_t *pong_buffer = nullptr;
	int current_buffer = 0; // 0=ping, 1=pong
	
	// ===== 中间结果缓冲区 =====
{% for node in dag_nodes %}
	{{ 'int8_t**' if node.num_outputs > 1 else 'int8_t*' }} {{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }} = nullptr;
{% endfor %}

	// ===== DAG执行 =====
{% for node in dag_nodes %}
	
	// ----- {{ node.slice_name }} -----{{ ' [ENTRY]' if node.is_entry else '' }}{{ ' [MERGE - 多输入]' if node.is_merge else '' }}{{ ' [EXIT]' if node.is_exit else '' }}
	ACENN_DEBUG_LITE_CODE(2, {{ loop.index }}, "Executing slice%d...", {{ loop.index }});
	
{% for alloc in node.stream_allocations %}
	// Allocate streaming concat output for {{ alloc.target }} before its first producer.
	{{ alloc.target_expr }} = (int8_t*)malloc({{ alloc.bytes }} * sizeof(int8_t));
	if ({{ alloc.target_expr }} == nullptr) {
			ACENN_DEBUG_LITE_CODE(12, {{ alloc.bytes }}, "streaming concat malloc failed for {{ alloc.target }}, bytes={{ alloc.bytes }}");
		return nullptr;
	}
{% endfor %}
{% if node.streaming_concat %}
	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat {{ node.slice_name }} already materialized, bytes={{ node.stream_total_bytes }}");
{% else %}
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice{{ loop.index }}_lma_start,
		(uint32_t)(uintptr_t)__slice{{ loop.index }}_vma_start,
		(uint32_t)(uintptr_t)__slice{{ loop.index }}_size
	);
{% if node.is_entry %}
	// Entry node: input expressions are chosen by tensor lifetime analysis.
	{{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }} = main_{{ node.function_name }}({{ node.call_args|join(', ') }});
{% elif node.is_merge %}
	// Merge node: input expressions are chosen by tensor lifetime analysis.
	{{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }} = main_{{ node.function_name }}({{ node.call_args|join(', ') }});
{% elif node.reuse_output_from_input %}
	// Single-input node: output reuses its last-use input buffer.
	{{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }} = {{ node.reuse_helper_name }}({{ node.reuse_source_expr }}, {{ node.reuse_source_expr }});
{% else %}
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	{{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }} = main_{{ node.function_name }}({{ node.call_args|join(', ') }});
{% endif %}
	if (!KUILOONG_CHECK_I8_OUTPUT({{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }}, {{ loop.index }})) {
		return nullptr;
	}
{% endif %}
{% for action in node.post_actions %}
	{{ action }}
{% endfor %}
{% for copy in node.stream_copies %}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if ({{ copy.target_expr }} == nullptr || {{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }} == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, {{ copy.bytes }}, "streaming concat input invalid for {{ copy.target }} from {{ node.slice_name }}");
		return nullptr;
	}
#endif
	concat_copy_i8({{ copy.target_expr }}, {{ copy.offset }}, {{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }}, {{ copy.bytes }});
	free({{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }});
	{{ node.slice_name }}_output{{ 's' if node.num_outputs > 1 else '' }} = nullptr;
{% endfor %}
{% if not node.is_exit %}
	
	// 预加载下一个节点的全局区到 {{ 'pong' if loop.index % 2 == 0 else 'ping' }} 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data({{ 'pong' if loop.index % 2 == 0 else 'ping' }}_buffer, next_global_addr, GLOBAL_SIZE);
{% endif %}
{% endfor %}

	// ===== 返回最终结果 =====
	ACENN_DEBUG_LITE_CODE(4, {{ num_nodes }}, "main_graph() completed!");
	
	return {{ exit_node.slice_name }}_output{{ 's' if exit_node.num_outputs > 1 else '' }};
}
"""

    # DAG版本的MAIN_CPP模板
    MAIN_CPP_DAG_TEMPLATE = """\
// main.cpp - DAG主程序入口
// 自动生成 - 由 generate_batch.py 生成

#include "kuiloong.hpp"
// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"

extern uint8_t __common_lma_end__[];

void system_init() {
	// 初始化系统组件
	
	const uint32_t common_lma_start = {{ mem.flash_origin }};
	const uint32_t common_vma_start = {{ mem.ram_origin }};
	uint32_t common_bytes = (uint32_t)(uintptr_t)__common_lma_end__ - common_lma_start;
	uint32_t transfer_words = (common_bytes + 3U) / 4U;
	
	DMA_Config dma_config;
	dma_config.src_addr = common_lma_start;
	dma_config.dst_addr = common_vma_start;
	dma_config.transfer_count = (uint16_t)transfer_words;
	dma_transfer_start(DMA_CH1, &dma_config);
	ACENN_DEBUG("DMA init copy: bytes=%u, words=%u, src=0x%x, dst=0x%x",
		common_bytes, transfer_words, dma_config.src_addr, dma_config.dst_addr);
	ACENN_DEBUG("System initialized!");
}
int main()
{
	system_init();
	ACENN_DEBUG("Kuiloong DAG sys started!");
	malloc_initial();
	ACENN_DEBUG("Allocating input buffers...");
{% for i in range(total_inputs) %}
	// 输入{{ i }}: global input {{ i }}
	ACENN_DEBUG("Allocate init over!");
	int8_t *input_{{ i }} = (int8_t *)malloc({{ entry_input_bytes[i] }} * sizeof(int8_t));
	for(int j = 0; j < {{ entry_input_bytes[i] }}; j++){
		input_{{ i }}[j] = (int8_t)(j % 256);
	}
{% endfor %}

	ACENN_DEBUG("Calling main_graph()...");
{% if exit_node.num_outputs == 1 %}
	int8_t *final_output = main_graph({% for i in range(total_inputs) %}input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});

	// 输出结果验证
	ACENN_DEBUG("Final output received!");
	// TODO: 验证输出结果

	// 释放内存
	free(final_output);
{% else %}
	int8_t **final_outputs = main_graph({% for i in range(total_inputs) %}input_{{ i }}{{ ', ' if not loop.last else '' }}{% endfor %});

	// 输出结果验证
	ACENN_DEBUG("Final outputs received!");
	// TODO: 验证输出结果

	// 释放内存
	for(int i = 0; i < {{ exit_node.num_outputs }}; i++){
		free(final_outputs[i]);
	}
	free(final_outputs);
{% endif %}
	// main_graph transfers input ownership to the last entry consumer.

	ACENN_DEBUG("kuiloongNN DAG execution completed!");

    finish_npu();
}
"""

    def __init__(self, dag_info: Dict, output_dir: str = "test/batch", source_dir: str = None):
        # DAGBatchCodeGenerator 使用 dag_info 而非 slices_info，不调用父类 __init__
        self.dag_info = dag_info
        self.dag_nodes = dag_info.get('dag_nodes', [])
        self.output_dir = output_dir
        self.source_dir = source_dir or output_dir
        self.num_nodes = len(self.dag_nodes)
        self.memory_config = self._select_memory_config()
        
        # 创建Jinja2环境
        self.jinja_env = Environment(
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True
        )
        
        # 注册自定义过滤器
        self.jinja_env.filters['enumerate'] = enumerate
        self.jinja_env.filters['last'] = lambda x: x[-1]
    
    @staticmethod
    def _align_dimension(dim: int, alignment: int = 16) -> int:
        return ((dim + alignment - 1) // alignment) * alignment

    @classmethod
    def _runtime_tensor_bytes(cls, shape) -> int:
        """Return the conservative runtime byte count for an int8 tensor buffer."""
        if not shape:
            return 1

        dims = [int(dim) for dim in shape]
        if len(dims) == 1:
            return cls._align_dimension(dims[0], 16)

        # SAU/GEMM paths pad the row dimension to 16 as well as the last dimension.
        if len(dims) == 2:
            return cls._align_dimension(dims[0], 16) * cls._align_dimension(dims[1], 16)

        if len(dims) == 4:
            # Runtime kernels use either compact NCHW with a padded W pitch or
            # channel-blocked output with C padded to 16. Reserve enough for
            # either physical layout without changing the logical tensor shape.
            n, c, h, w = dims
            width_padded = n * c * h * cls._align_dimension(w, 16)
            channel_padded = n * cls._align_dimension(c, 16) * h * w
            return max(width_padded, channel_padded)

        dims[-1] = cls._align_dimension(dims[-1], 16)
        size = 1
        for dim in dims:
            size *= dim
        return size

    @staticmethod
    def _logical_tensor_bytes(shape) -> int:
        """Return the logical int8 element count without runtime padding."""
        if not shape:
            return 1

        size = 1
        for dim in shape:
            size *= int(dim)
        return size

    def _load_node_io(self, node: Dict) -> Dict:
        candidates = [
            f"main_{node['function_name']}_graph_io.json",
            f"{node['function_name']}_graph_io.json",
            f"main_{node['slice_name']}_graph_io.json",
            f"{node['slice_name']}_graph_io.json",
        ]
        for base_dir in [self.output_dir, self.source_dir]:
            for filename in candidates:
                path = os.path.join(base_dir, filename)
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8') as f:
                        return json.load(f)
        return {}

    def _load_slice_source(self, node: Dict) -> str:
        candidates = [
            f"{node['function_name']}.py",
            f"{node['slice_name']}.py",
            f"main_{node['function_name']}.py",
            f"main_{node['slice_name']}.py",
        ]
        for base_dir in [self.output_dir, self.source_dir]:
            for filename in candidates:
                path = os.path.join(base_dir, filename)
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8') as f:
                        return f.read()
        return ""

    def _function_param_names(self, node: Dict) -> List[str]:
        source = self._load_slice_source(node)
        if not source:
            return []

        patterns = [
            rf"def\s+main_{re.escape(node['function_name'])}\s*\(([^)]*)\)",
            rf"def\s+main_{re.escape(node['slice_name'])}\s*\(([^)]*)\)",
        ]
        match = None
        for pattern in patterns:
            match = re.search(pattern, source)
            if match:
                break
        if not match:
            return []

        params = []
        for item in match.group(1).split(','):
            name = item.strip()
            if name:
                params.append(name.split('=')[0].strip())
        return params

    @staticmethod
    def _split_call_args(args: str) -> List[str]:
        parts = []
        current = []
        depth = 0
        for ch in args:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            if ch == ',' and depth == 0:
                parts.append(''.join(current).strip())
                current = []
            else:
                current.append(ch)
        tail = ''.join(current).strip()
        if tail:
            parts.append(tail)
        return parts

    def _slice_calls(self, node: Dict):
        source = self._load_slice_source(node)
        if not source:
            return []

        calls = []
        for match in re.finditer(r"\b(Kui_[A-Za-z0-9_]+)\s*\(([^()\n]*)\)", source):
            calls.append((match.group(1), self._split_call_args(match.group(2))))
        return calls

    def _conv_to_reuse_info(self, node: Dict):
        params = self._function_param_names(node)
        if len(params) != 1:
            return None

        source = self._load_slice_source(node)
        if not source:
            return None

        match = re.search(
            r"\s*(?P<lhs>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*Kui_Conv[A-Za-z0-9_]*\((?P<args>.*)\)\s*$",
            source,
            re.MULTILINE,
        )
        if not match:
            return None

        lhs = match.group('lhs')
        if not re.search(rf"\breturn\s+{re.escape(lhs)}\b", source):
            return None

        args = self._split_call_args(match.group('args'))
        if len(args) != 17 or args[0] != params[0]:
            return None

        try:
            batch = int(args[1])
            in_c = int(args[2])
            in_h = int(args[3])
            in_w = int(args[4])
            out_c = int(args[6])
            kernel_c = int(args[7])
            kernel_h = int(args[8])
            kernel_w = int(args[9])
            bias_len = int(args[11])
            stride = int(args[12])
            pad_h = int(args[13])
            pad_w = int(args[14])
            scale_n = int(args[16])
        except ValueError:
            return None

        # Conservative first version: only same-shape padded 3x3 Conv2d with bias.
        if not (
            batch == 1
            and kernel_h == 3
            and kernel_w == 3
            and stride == 1
            and pad_h == 1
            and pad_w == 1
            and in_c == out_c
            and kernel_c == in_c
            and bias_len == out_c
            and scale_n == 1
        ):
            return None

        return {
            'call_args': ['input_0'] + args[1:16] + [args[16]],
            'externs': [
                {'ctype': 'int8_t', 'name': args[5]},
                {'ctype': 'int16_t', 'name': args[10]},
                {'ctype': 'int16_t', 'name': args[15]},
            ],
        }

    def _can_reuse_input_buffer(self, node: Dict, input_index: int) -> bool:
        if input_index != 0 or node.get('num_inputs', 1) != 1 or node.get('num_outputs', 1) != 1:
            return False
        info = self._conv_to_reuse_info(node)
        if not info:
            return False
        inputs = node.get('io', {}).get('inputs', [])
        outputs = node.get('io', {}).get('outputs', [])
        if not inputs or not outputs:
            return False
        input_bytes = self._runtime_tensor_bytes(inputs[0].get('shape', []))
        output_bytes = self._runtime_tensor_bytes(outputs[0].get('shape', []))
        return output_bytes <= input_bytes

    @staticmethod
    def _call_aliases_first_arg(func_name: str) -> bool:
        return func_name in {
            'Kui_Relu',
            'Kui_LeakyRelu',
            'Kui_Add_NCHW',
            'Kui_Clip_NCHW',
            'Kui_Mul_NCHW',
            'Kui_Div',
            'Kui_Floor',
            'Kui_Flatten',
            'Kui_Reshape',
            'Kui_Concat',
            'Kui_Transpose',
            'Kui_Unsqueeze',
            'Kui_Squeeze',
            'Kui_Gather',
            'Kui_Expand',
        }

    @classmethod
    def _call_mutates_arg(cls, func_name: str, arg_index: int) -> bool:
        mutates_first = {
            'Kui_Add',
            'Kui_Clip',
        }
        frees_first = {
            'Kui_GlobalAveragePool',
            'Kui_Gemm',
            'Kui_Gemm_Aligned',
            'Kui_Gemm_PackedB',
            'Kui_Softmax',
        }
        return arg_index == 0 and (
            func_name in mutates_first
            or func_name in frees_first
            or cls._call_aliases_first_arg(func_name)
        )

    @staticmethod
    def _call_releases_arg(func_name: str, arg_index: int) -> bool:
        frees_first = {
            'Kui_GlobalAveragePool',
            'Kui_Gemm',
            'Kui_Gemm_Aligned',
            'Kui_Gemm_PackedB',
            'Kui_Softmax',
        }
        return arg_index == 0 and func_name in frees_first

    @staticmethod
    def _call_is_readonly_arg(func_name: str, arg_index: int) -> bool:
        readonly_all = {
            'Kui_Conv',
            'Kui_Conv_1D',
            'Kui_Conv_2D',
            'Kui_Conv_2D_PackedB',
            'Kui_Conv_DW2D',
            'Kui_Conv_DW2D_PackedW',
            'Kui_Conv_IM2COL',
            'Kui_Conv_NoBias',
            'Kui_Conv_NoBias_1D',
            'Kui_Conv_NoBias_2D',
            'Kui_Conv_NoBias_DW1D',
            'Kui_Conv_NoBias_DW2D',
            'Kui_Conv_NoBias_DW2D_PackedW',
            'Kui_Conv_NoBias_IM2COL',
            'Kui_Conv_NoBias_PW1D',
            'Kui_Conv_NoBias_PW1D_PackedB',
            'Kui_Conv_NoBias_PW2D',
            'Kui_Conv_NoBias_PW2D_PackedB',
            'Kui_Conv_NoBias_NoFree_PackedW',
            'Kui_Conv_NoFree_PackedW',
            'Kui_Conv_PW1D',
            'Kui_Conv_PW1D_PackedB',
            'Kui_Conv_PW2D',
            'Kui_Conv_PW2D_PackedB',
            'Kui_Gemm_NoBias',
        }
        readonly_nonfirst = {
            'Kui_Add',
            'Kui_Add_NCHW',
            'Kui_Clip',
            'Kui_Clip_NCHW',
        }
        if func_name in readonly_all:
            return True
        return func_name in readonly_nonfirst and arg_index > 0

    def _node_input_is_readonly(self, node: Dict, input_index: int) -> bool:
        params = self._function_param_names(node)
        if input_index >= len(params):
            return False
        param = params[input_index]
        saw_readonly_use = False
        for func_name, args in self._slice_calls(node):
            for arg_index, arg in enumerate(args):
                if arg != param:
                    continue
                if self._call_mutates_arg(func_name, arg_index):
                    return False
                if self._call_is_readonly_arg(func_name, arg_index):
                    saw_readonly_use = True
                else:
                    return False
        return saw_readonly_use

    def _node_input_released_internally(self, node: Dict, input_index: int) -> bool:
        params = self._function_param_names(node)
        if input_index >= len(params):
            return False
        param = params[input_index]

        aliases = {name: name for name in params}

        def resolve(name: str):
            seen = set()
            current = name
            while current in aliases and current not in seen:
                seen.add(current)
                next_name = aliases[current]
                if next_name == current:
                    return current
                current = next_name
            return current

        source = self._load_slice_source(node)
        for line in source.splitlines():
            match = re.match(
                r"\s*(?:(?P<lhs>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*)?(?P<func>Kui_[A-Za-z0-9_]+)\((?P<args>.*)\)\s*$",
                line,
            )
            if not match:
                continue
            lhs = match.group('lhs')
            func_name = match.group('func')
            args = self._split_call_args(match.group('args'))
            for arg_index, arg in enumerate(args):
                if resolve(arg) == param and self._call_releases_arg(func_name, arg_index):
                    return True
            if lhs and args:
                if self._call_aliases_first_arg(func_name):
                    aliases[lhs] = resolve(args[0])
                else:
                    aliases.pop(lhs, None)
        return False

    def _node_output_alias_input_index(self, node: Dict):
        params = self._function_param_names(node)
        if not params:
            return None
        source = self._load_slice_source(node)

        for idx, param in enumerate(params):
            if re.search(rf"\breturn\s+{re.escape(param)}\b", source):
                return idx

        assignments = {}
        for line in source.splitlines():
            match = re.match(
                r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(Kui_[A-Za-z0-9_]+)\((.*)\)\s*$",
                line,
            )
            if not match:
                continue
            var_name, func_name, args_text = match.groups()
            args = self._split_call_args(args_text)
            if self._call_aliases_first_arg(func_name) and args:
                assignments[var_name] = args[0]

        return_match = re.search(r"\breturn\s+([A-Za-z_][A-Za-z0-9_]*)\b", source)
        if return_match:
            alias = return_match.group(1)
            seen = set()
            while alias in assignments and alias not in seen:
                seen.add(alias)
                alias = assignments[alias]
            if alias in params:
                return params.index(alias)
        return None

    def _is_concat_node(self, node: Dict) -> bool:
        if not node.get('is_merge') or node.get('num_outputs', 1) != 1:
            return False
        return "Kui_Concat" in self._load_slice_source(node)

    def _node_output_bytes(self, node: Dict) -> int:
        outputs = node.get('io', {}).get('outputs', [])
        if outputs:
            return self._runtime_tensor_bytes(outputs[0].get('shape', []))
        return 1024

    def _node_logical_output_bytes(self, node: Dict) -> int:
        outputs = node.get('io', {}).get('outputs', [])
        if outputs:
            return self._logical_tensor_bytes(outputs[0].get('shape', []))
        return self._node_output_bytes(node)

    def _node_allocated_output_bytes(self, node: Dict, node_by_name: Dict,
                                     seen=None) -> int:
        # Follow in-place aliases to the buffer that physically owns the output.
        if seen is None:
            seen = set()
        node_name = node.get('slice_name')
        if node_name in seen:
            return self._node_output_bytes(node)
        seen.add(node_name)

        if node.get('streaming_concat'):
            return int(node.get('stream_total_bytes') or self._node_logical_output_bytes(node))

        alias_input_index = self._node_output_alias_input_index(node)
        inputs = node.get('inputs', [])
        if alias_input_index is not None and alias_input_index < len(inputs):
            source_node = node_by_name.get(inputs[alias_input_index])
            if source_node is not None:
                return self._node_allocated_output_bytes(source_node, node_by_name, seen)

        return self._node_output_bytes(node)

    def _stream_concat_target_bytes(self, concat_node: Dict, logical_bytes: int) -> int:
        node_logical_bytes = self._node_logical_output_bytes(concat_node)
        return max(node_logical_bytes, logical_bytes)

    def _graph_input_bytes(self, index: int, entry_node: Dict) -> int:
        inputs = entry_node.get('io', {}).get('inputs', [])
        if index < len(inputs):
            return self._runtime_tensor_bytes(inputs[index].get('shape', []))
        return 1024

    def _output_expr(self, node: Dict) -> str:
        suffix = "s" if node.get('num_outputs', 1) > 1 else ""
        return f"{node['slice_name']}_output{suffix}"

    def _prepare_lifetime_call_args(self, entry_nodes: List[Dict],
                                    node_by_name: Dict,
                                    global_input_names: List[str]):
        edge_consumers = {}
        for node in self.dag_nodes:
            for input_index, source_name in enumerate(node.get('inputs', [])):
                edge_consumers.setdefault(source_name, []).append((node['slice_name'], input_index))

        edge_positions = {}
        for source_name, consumers in edge_consumers.items():
            for pos, consumer in enumerate(consumers):
                edge_positions[(source_name, consumer[0], consumer[1])] = pos

        input_consumers = {}
        for entry in entry_nodes:
            for local_idx, global_idx in enumerate(entry.get('entry_input_indices', [0])):
                input_consumers.setdefault(global_idx, []).append((entry['slice_name'], local_idx))

        input_positions = {}
        for global_idx, consumers in input_consumers.items():
            for pos, consumer in enumerate(consumers):
                input_positions[(global_idx, consumer[0], consumer[1])] = pos

        for node in self.dag_nodes:
            call_args = []
            post_actions = []
            node['reuse_output_from_input'] = False
            node['reuse_helper_name'] = ''
            node['reuse_source_expr'] = ''
            node['reuse_info'] = None
            if node.get('streaming_concat'):
                node['call_args'] = call_args
                node['post_actions'] = post_actions
                continue
            alias_input_index = self._node_output_alias_input_index(node)
            if node.get('is_entry'):
                indices = node.get('entry_input_indices', [0])
                for local_idx, global_idx in enumerate(indices):
                    expr = f"input_{global_idx}"
                    consumers = input_consumers.get(global_idx, [])
                    pos = input_positions.get((global_idx, node['slice_name'], local_idx), len(consumers) - 1)
                    is_last = pos >= len(consumers) - 1
                    if not is_last and not self._node_input_is_readonly(node, local_idx):
                        bytes_count = self._graph_input_bytes(local_idx, node)
                        expr = f"clone_i8_buffer({expr}, {bytes_count})"
                    elif is_last:
                        if alias_input_index == local_idx or self._node_input_released_internally(node, local_idx):
                            post_actions.append(f"input_{global_idx} = nullptr;")
                        else:
                            post_actions.append(f"free(input_{global_idx});")
                            post_actions.append(f"input_{global_idx} = nullptr;")
                    call_args.append(expr)
            else:
                for input_index, source_name in enumerate(node.get('inputs', [])):
                    source_node = node_by_name[source_name]
                    expr = self._output_expr(source_node)
                    consumers = edge_consumers.get(source_name, [])
                    pos = edge_positions.get((source_name, node['slice_name'], input_index), len(consumers) - 1)
                    is_last = pos >= len(consumers) - 1
                    if not is_last and not self._node_input_is_readonly(node, input_index):
                        clone_bytes = self._node_allocated_output_bytes(source_node, node_by_name)
                        expr = f"clone_i8_buffer({expr}, {clone_bytes})"
                    elif is_last:
                        source_expr = self._output_expr(source_node)
                        if self._can_reuse_input_buffer(node, input_index):
                            node['reuse_output_from_input'] = True
                            node['reuse_source_expr'] = source_expr
                            node['reuse_helper_name'] = f"main_{node['function_name']}_reuse"
                            node['reuse_info'] = self._conv_to_reuse_info(node)
                            post_actions.append(f"{source_expr} = nullptr;")
                        elif alias_input_index == input_index or self._node_input_released_internally(node, input_index):
                            post_actions.append(f"{source_expr} = nullptr;")
                        else:
                            post_actions.append(f"free({source_expr});")
                            post_actions.append(f"{source_expr} = nullptr;")
                    call_args.append(expr)
            node['call_args'] = call_args
            node['post_actions'] = post_actions

    def _init_streaming_fields(self):
        for node in self.dag_nodes:
            node['stream_allocations'] = []
            node['stream_copies'] = []
            node['streaming_concat'] = False
            node['stream_total_bytes'] = 0

    def _prepare_streaming_concat(self, node_by_name: Dict):
        self._init_streaming_fields()

        for concat_node in self.dag_nodes:
            input_names = concat_node.get('inputs', [])
            if len(input_names) < 2 or not self._is_concat_node(concat_node):
                continue

            producers = []
            streamable = True
            for input_name in input_names:
                producer = node_by_name.get(input_name)
                if producer is None or producer.get('num_outputs', 1) != 1:
                    streamable = False
                    break
                if producer.get('index', 0) >= concat_node.get('index', 0):
                    streamable = False
                    break
                successors = producer.get('successors', [])
                if len(successors) != 1 or successors[0] != concat_node['slice_name']:
                    streamable = False
                    break
                producers.append(producer)

            if not streamable:
                continue

            logical_offset = 0
            for producer in producers:
                bytes_count = self._node_logical_output_bytes(producer)
                producer['stream_copies'].append({
                    'target': concat_node['slice_name'],
                    'target_expr': self._output_expr(concat_node),
                    'offset': logical_offset,
                    'bytes': bytes_count,
                })
                logical_offset += bytes_count

            target_bytes = self._stream_concat_target_bytes(concat_node, logical_offset)

            first_producer = min(producers, key=lambda node: node.get('index', 0))
            first_producer['stream_allocations'].append({
                'target': concat_node['slice_name'],
                'target_expr': self._output_expr(concat_node),
                'bytes': target_bytes,
            })

            concat_node['streaming_concat'] = True
            concat_node['stream_total_bytes'] = target_bytes

    def _prepare_dag_context(self):
        """准备DAG模板上下文"""
        entry_nodes = [n for n in self.dag_nodes if n.get('is_entry')]
        exit_node = None
        for node in self.dag_nodes:
            if node.get('is_exit'):
                exit_node = node

        if not entry_nodes:
            raise ValueError(
                "DAG 中未找到入口节点（is_entry=True），请检查 dag_info 数据"
            )
        if exit_node is None:
            raise ValueError(
                "DAG 中未找到出口节点（is_exit=True），请检查 dag_info 数据"
            )

        # 节点名称 -> 节点的映射，供模板查找前驱节点的输出变量名后缀
        node_by_name = {node['slice_name']: node for node in self.dag_nodes}
        for node in self.dag_nodes:
            node['io'] = self._load_node_io(node)
            if node['io']:
                node['num_inputs'] = len(node['io'].get('inputs', [])) or node.get('num_inputs', 1)
                node['num_outputs'] = len(node['io'].get('outputs', [])) or node.get('num_outputs', 1)

        # 按外部输入名 flatten 成全局输入列表，去重
        global_input_names = []
        global_input_entry_map = []      # [(entry_node, local_input_idx), ...]
        seen = set()
        for entry in entry_nodes:
            ext_inputs = entry.get('external_inputs', [])
            if not ext_inputs:
                ext_inputs = [f'_input_{entry["slice_name"]}']
            for local_idx, name in enumerate(ext_inputs):
                if name not in seen:
                    seen.add(name)
                    global_input_names.append(name)
                    global_input_entry_map.append((entry, local_idx))

        entry_input_bytes = [
            self._graph_input_bytes(local_idx, entry)
            for entry, local_idx in global_input_entry_map
        ]

        # 给每个 entry node 标记它的全局输入索引
        for entry in entry_nodes:
            ext_inputs = entry.get('external_inputs', [])
            if not ext_inputs:
                ext_inputs = [f'_input_{entry["slice_name"]}']
            entry['entry_input_indices'] = [
                global_input_names.index(name) for name in ext_inputs
            ]

        self._prepare_streaming_concat(node_by_name)
        self._prepare_lifetime_call_args(entry_nodes, node_by_name, global_input_names)

        reuse_helpers = []
        reuse_externs_by_name = {}
        for node in self.dag_nodes:
            if not node.get('reuse_output_from_input'):
                continue
            info = node.get('reuse_info') or self._conv_to_reuse_info(node)
            if not info:
                continue
            reuse_helpers.append({
                'name': node['reuse_helper_name'],
                'call_args': info['call_args'],
            })
            for ext in info['externs']:
                reuse_externs_by_name[ext['name']] = ext
        reuse_externs = list(reuse_externs_by_name.values())

        return {
            'dag_nodes': self.dag_nodes,
            'dag_info': self.dag_info,
            'entry_nodes': entry_nodes,
            'entry_node': entry_nodes[0],
            'exit_node': exit_node,
            'num_nodes': self.num_nodes,
            'node_by_name': node_by_name,
            'entry_input_bytes': entry_input_bytes,
            'total_inputs': len(global_input_names),
            'reuse_helpers': reuse_helpers,
            'reuse_externs': reuse_externs,
            'mem': self.memory_config,
            'range': range,
            'enumerate': enumerate
        }
    
    def generate_hpp_file(self, output_path: str = None):
        """生成DAG版本的kuiloong.hpp头文件"""
        if output_path is None:
            output_path = os.path.join(self.output_dir, "kuiloong.hpp")
        
        template = self.jinja_env.from_string(self.KUILOONG_HPP_DAG_TEMPLATE)
        context = self._prepare_dag_context()
        hpp_content = template.render(**context)
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(hpp_content)
        
        print(f"✓ 已生成 {output_path}")
        return hpp_content
    
    def generate_main_graph_cpp_file(self, output_path: str = None):
        """生成DAG版本的main_graph.cpp文件"""
        if output_path is None:
            output_path = os.path.join(self.output_dir, "main_graph.cpp")
        
        template = self.jinja_env.from_string(self.MAIN_GRAPH_CPP_DAG_TEMPLATE)
        context = self._prepare_dag_context()
        cpp_content = template.render(**context)
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(cpp_content)
        
        print(f"✓ 已生成 {output_path}")
        return cpp_content
    
    def generate_main_cpp_file(self, output_path: str = None):
        """生成DAG版本的main.cpp文件"""
        if output_path is None:
            output_path = os.path.join(self.output_dir, "main.cpp")

        template = self.jinja_env.from_string(self.MAIN_CPP_DAG_TEMPLATE)
        context = self._prepare_dag_context()
        cpp_content = template.render(**context)

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(cpp_content)

        print(f"✓ 已生成 {output_path}")
        return cpp_content

    def generate_lds_file(self, output_path: str = None):
        """生成DAG版本的链接脚本"""
        if output_path is None:
            output_path = os.path.join(self.output_dir, "model_inference.lds")
        
        # 使用自己的LDS模板
        template = self.jinja_env.from_string(self.LDS_TEMPLATE)
        
        # 构建兼容父类模板的上下文
        context = {
            'num_slices': self.num_nodes,
            'mem': self.memory_config,
            'range': range,
        }
        
        lds_content = template.render(**context)
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(lds_content)
        
        print(f"✓ 已生成 {output_path}")
        return lds_content
