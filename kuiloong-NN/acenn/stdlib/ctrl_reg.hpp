//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       ctrl_reg.hpp                                                //
// Project Name:    ACENN                                                       //
// Language:        cpp                                                         //
//                                                                              //
// Description:     Some configs                                                //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#pragma once
#ifndef __CTRL_REG_HPP__
#define __CTRL_REG_HPP__

#include "stdint.h"


/****************************************************************************************************/
/*                                      ctrl reg operation                                          */
/****************************************************************************************************/
#define CTRL_REG_WRITE(address, value)   (*(volatile uint32_t *)(address)) = (value)

#define CTRL_REG_READ(address)           (*(volatile uint32_t *)(address))



/****************************************************************************************************/
/*                                      ctrl reg address                                            */
/****************************************************************************************************/

#define CTRL_REG_INSERT     0x4001E000
#define CTRL_REG_CTRL       (CTRL_REG_INSERT + 0x00)
#define CTRL_REG_STATUS     (CTRL_REG_INSERT + 0x04)
#define BINARY_ADDR_START   (CTRL_REG_INSERT + 0x08)
#define BINARY_ADDR_END     (CTRL_REG_INSERT + 0x0c)
#define INPUT_ADDR_START    (CTRL_REG_INSERT + 0x10)
#define INPUT_ADDR_END      (CTRL_REG_INSERT + 0x14)
#define OUTPUT_ADDR_START   (CTRL_REG_INSERT + 0x18)
#define OUTPUT_ADDR_END     (CTRL_REG_INSERT + 0x1c)
#define CTRL_REG_CLK_CTRL   (CTRL_REG_INSERT + 0x30)
#define CTRL_REG_EXT_IRQ_ENABLE   (CTRL_REG_INSERT + 0x100)
#define CTRL_REG_EXT_IRQ_RAW      (CTRL_REG_INSERT + 0x104)
#define CTRL_REG_SOFT_IRQ         (CTRL_REG_INSERT + 0x108)
#define CTRL_REG_EXT_IRQ_PENDING  (CTRL_REG_INSERT + 0x10c)

#define CTRL_CLK_VEU_EN     (1u << 0)
#define CTRL_CLK_SAU_EN     (1u << 1)
#define CTRL_CLK_ALL_EN     (CTRL_CLK_VEU_EN | CTRL_CLK_SAU_EN)

#define CTRL_EXT_IRQ_DMA_DONE_NUM   8u
#define CTRL_EXT_IRQ_DMA_DONE_MASK  (1u << CTRL_EXT_IRQ_DMA_DONE_NUM)


/****************************************************************************************************/
/*                                      ctrl reg function                                           */
/****************************************************************************************************/
#define USE_CTRL_REG_FUNCTION 1

#ifdef USE_CTRL_REG_FUNCTION

void ctrl_reg_write(int value);

int ctrl_reg_read(void);

void npu_finish();

void npu_error();

uint32_t ctrl_clock_read(void);

void ctrl_clock_set(uint32_t value);

void ctrl_clock_enable(uint32_t mask);

void ctrl_clock_disable(uint32_t mask);

void veu_clock_enable(void);

void veu_clock_disable(void);

void sau_clock_enable(void);

void sau_clock_disable(void);

void accelerator_clock_enable_all(void);

void accelerator_clock_disable_all(void);


#endif

#endif
