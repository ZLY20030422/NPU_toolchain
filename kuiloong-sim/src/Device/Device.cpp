//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu                                                  //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       Device.cpp                                                    //
// Project Name:    Spirit                                                      //
// Language:        cpp                                                         //
//                                                                              //
// Description:     The source file of Device model                             //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#include "Device.hpp"
#include <fstream>
#include <iostream>

Device::Device()
{
}

Device::~Device()
{
}

void Device::init()
{
    this->peripherals_bus.enable    = 0;
    this->peripherals_bus.wstrb     = 0;
    this->peripherals_bus.addr      = 0;
    this->peripherals_bus.wdata     = 0;
    this->peripherals_bus.rdata     = 0;

    this->csr_bus.re                = 0;
    this->csr_bus.we                = 0;
    this->csr_bus.write_type        = 0;
    this->csr_bus.wstrb             = 0;
    this->csr_bus.addr              = 0;
    this->csr_bus.wdata1            = 0;
    this->csr_bus.wdata2            = 0;
    this->csr_bus.rdata             = 0;
}

void Device::run()
{
}

long int Device::get_peripherals_bus_enable()
{
    return this->peripherals_bus.enable;
}

long int Device::get_peripherals_bus_wstrb()
{
    return this->peripherals_bus.wstrb;
}

long int Device::get_peripherals_bus_addr()
{
    return this->peripherals_bus.addr;
}

long int Device::get_peripherals_bus_wdata()
{
    return this->peripherals_bus.wdata;
}

long int Device::get_peripherals_bus_rdata()
{
    return this->peripherals_bus.rdata;
}

void Device::set_peripherals_bus_enable(long int data)
{
    this->peripherals_bus.enable = data;
}

void Device::set_peripherals_bus_wstrb(long int data)
{
    this->peripherals_bus.wstrb = data;
}

void Device::set_peripherals_bus_addr(long int data)
{
    this->peripherals_bus.addr = data;
}

void Device::set_peripherals_bus_wdata(long int data)
{
    this->peripherals_bus.wdata = data;
}

void Device::set_peripherals_bus_rdata(long int data)
{
    this->peripherals_bus.rdata = data;
}

long int Device::get_csr_bus_re()
{
    return this->csr_bus.re;
}
long int Device::get_csr_bus_we()
{
    return this->csr_bus.we;
}
long int Device::get_csr_bus_write_type()
{
    return this->csr_bus.write_type;
}
long int Device::get_csr_bus_wstrb()
{
    return this->csr_bus.wstrb;
}
long int Device::get_csr_bus_addr()
{
    return this->csr_bus.addr;
}
long int Device::get_csr_bus_wdata1()
{
    return this->csr_bus.wdata1;
}
long int Device::get_csr_bus_wdata2()
{
    return this->csr_bus.wdata2;
}
long int Device::get_csr_bus_rdata()
{
    return this->csr_bus.rdata;
}
long int Device::get_csr_bus_vestart()
{
    return this->csr_bus.vestart;
}
void Device::set_csr_bus_re(long int data)
{
    this->csr_bus.re = data;
}
void Device::set_csr_bus_we(long int data)
{
    this->csr_bus.we = data;
}
void Device::set_csr_bus_write_type(long int data)
{
    this->csr_bus.write_type = data;
}
void Device::set_csr_bus_wstrb(long int data)
{
    this->csr_bus.wstrb = data;
}
void Device::set_csr_bus_addr(long int data)
{
    this->csr_bus.addr = data;
}
void Device::set_csr_bus_wdata1(long int data)
{
    this->csr_bus.wdata1 = data;
}
void Device::set_csr_bus_wdata2(long int data)
{
    this->csr_bus.wdata2 = data;
}
void Device::set_csr_bus_rdata(long int data)
{
    this->csr_bus.rdata = data;
}
void Device::set_csr_bus_vestart(long int data)
{
    this->csr_bus.vestart = data;
}
