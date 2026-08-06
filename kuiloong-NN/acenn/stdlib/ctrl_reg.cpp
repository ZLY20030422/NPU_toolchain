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

#ifndef __CTRL_REG_CPP__
#define __CTRL_REG_CPP__

#include "stdlib/ctrl_reg.hpp"

/****************************************************************************************************/
/*                                      ctrl reg function                                           */
/****************************************************************************************************/
#ifdef USE_CTRL_REG_FUNCTION

void ctrl_reg_write(int value)
{
    CTRL_REG_WRITE(CTRL_REG_STATUS, value);
}

int ctrl_reg_read(void)
{
    return CTRL_REG_READ(CTRL_REG_STATUS);
}

void npu_finish()
{
    CTRL_REG_WRITE(CTRL_REG_STATUS, 0x2);
}

void npu_error()
{
    CTRL_REG_WRITE(CTRL_REG_STATUS, 0x4);
}

uint32_t ctrl_clock_read(void)
{
    return CTRL_REG_READ(CTRL_REG_CLK_CTRL);
}

void ctrl_clock_set(uint32_t value)
{
    CTRL_REG_WRITE(CTRL_REG_CLK_CTRL, value);
}

void ctrl_clock_enable(uint32_t mask)
{
    uint32_t value = CTRL_REG_READ(CTRL_REG_CLK_CTRL);
    value |= mask;
    CTRL_REG_WRITE(CTRL_REG_CLK_CTRL, value);
}

void ctrl_clock_disable(uint32_t mask)
{
    uint32_t value = CTRL_REG_READ(CTRL_REG_CLK_CTRL);
    value &= ~mask;
    CTRL_REG_WRITE(CTRL_REG_CLK_CTRL, value);
}

void veu_clock_enable(void)
{
    ctrl_clock_enable(CTRL_CLK_VEU_EN);
}

void veu_clock_disable(void)
{
    ctrl_clock_disable(CTRL_CLK_VEU_EN);
}

void sau_clock_enable(void)
{
    ctrl_clock_enable(CTRL_CLK_SAU_EN);
}

void sau_clock_disable(void)
{
    ctrl_clock_disable(CTRL_CLK_SAU_EN);
}

void accelerator_clock_enable_all(void)
{
    ctrl_clock_enable(CTRL_CLK_ALL_EN);
}

void accelerator_clock_disable_all(void)
{
    ctrl_clock_disable(CTRL_CLK_ALL_EN);
}


#endif

#endif
