//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu 						                            //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       config.hpp                                                  //
// Project Name:    ACENN                                                       //
// Language:        cpp                                                         //
//                                                                              //
// Description:     Some configs                                                //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#pragma once
#ifndef __CONFIG_HPP__
#define __CONFIG_HPP__

/****************************************************************************************************/
/*                                      debug flag                                                  */
/****************************************************************************************************/
// switch of ACENN_DEBUG() print func
// 默认开启，可由编译命令关闭: -DKUILOONG_NODEBUG
#ifndef KUILOONG_NODEBUG
#define KUILOONG_DEBUG
#endif

// switch of memory allocation debug
#define DEBUG_MALLOC 1

#define ENABLE_MEMORY_GUARD  1     // 启用内存保护


/****************************************************************************************************/
/*                                      mem algorithms                                            */
/****************************************************************************************************/
// runtime 配置
//  4M RAM: 0x20000000 - 0x203FFFFF
//  分配: 全局(256K) + 堆(3.5M) + 栈(256K)
// #define STACK_END     0x203FFFFC
// #define STACK_START   0x203C0000
// #define MEM_END       0x203BFFFF
// #define MEM_START     0x20040000
// #define GLOBAL_END    0x2003FFFF
// #define GLOBAL_START  0x20000000


// lkssfull 配置
//  分配: 全局(32KB+32KB) + 堆(28KB) + 栈(4KB)
// #define STACK_END     0x20027FFC
// #define STACK_START   0x20027000
// #define MEM_END       0x20026FFF
// #define MEM_START     0x20020000
// #define GLOBALA_END   0x2001FFFF
// #define GLOBALA_START 0x20018000
// #define GLOBALB_END   0x20017FFF
// #define GLOBALB_START 0x20010000
// #define INSTR_END     0x2000FFFF
// #define INSTR_START   0x2000C000

// #define FLASH_END     0x0001BFFF
// #define FLASH_START   0x00000000

// lkssfull 配置(扩大存储版)
extern char linker_system_start[];
extern char linker_system_end[];
extern char linker_heap_start[];
extern char linker_heap_end[];
extern char linker_stack_start[];
extern char linker_stack_end[];

#define GLOBALB_END   0x20047FFF
#define GLOBALB_START 0x20030000
#define GLOBALA_END   0x2002FFFF
#define GLOBALA_START 0x20018000
#define STACK_END     ((uintptr_t)linker_stack_end)
#define STACK_START   ((uintptr_t)linker_stack_start)
#define MEM_END       ((uintptr_t)linker_heap_end)
#define MEM_START     ((uintptr_t)linker_heap_start)
#define SYSTEM_END    ((uintptr_t)linker_system_end)
#define SYSTEM_START  ((uintptr_t)linker_system_start)
#define INSTR_END     0x2000DFFF
#define INSTR_START   0x20008000

#define FLASH_END     0x0001BFFF
#define FLASH_START   0x00000000

// select malloc algo
// #define USE_SLAB 1
#define USE_FIRST_FIT 1

// 一个页的大小
#define PAGE_SHIFT_ 10
// buddy算法最大分配的阶
#define MAX_PAGE_NUM_EXP 4

#endif
