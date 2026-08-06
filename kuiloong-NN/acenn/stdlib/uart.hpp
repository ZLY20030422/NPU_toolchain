//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu                                                  //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       uart.hpp                                                    //
// Project Name:    ACENN                                                       //
// Language:        cpp                                                         //
//                                                                              //
// Description:     Output and read characters through UART                     //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#pragma once
#ifndef __UART_HPP__
#define __UART_HPP__

#include <stdint.h>

#define REG_WRITE(address, value) (*(volatile uint32_t *)(address)) = (value)
#define REG_READ(address) (*(volatile uint32_t *)(address))

#define USE_XILINX_UARTLITE 1

#ifdef __cplusplus
extern "C" {
#endif

#ifdef USE_XILINX_UARTLITE
    void uart_putc(int c);

    void uart_puts(char *p);
#endif

#ifdef __cplusplus
}
#endif

#endif
