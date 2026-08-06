//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu                                                  //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       Device.hpp                                                  //
// Project Name:    Spirit                                                      //
// Language:        cpp                                                         //
//                                                                              //
// Description:     The header file of Device model                             //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#ifndef __DEVICE_H__
#define __DEVICE_H__

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <climits>

class Device
{
    public:
        Device();
        ~Device();
        
        virtual void init();
        virtual void run();

        virtual long int get_peripherals_bus_enable();
        virtual long int get_peripherals_bus_wstrb();
        virtual long int get_peripherals_bus_addr();
        virtual long int get_peripherals_bus_wdata();
        virtual long int get_peripherals_bus_rdata();
        virtual void set_peripherals_bus_enable(long int data);
        virtual void set_peripherals_bus_wstrb(long int data);
        virtual void set_peripherals_bus_addr(long int data);
        virtual void set_peripherals_bus_wdata(long int data);
        virtual void set_peripherals_bus_rdata(long int data);

        virtual long int get_csr_bus_re();
        virtual long int get_csr_bus_we();
        virtual long int get_csr_bus_write_type();
        virtual long int get_csr_bus_wstrb();
        virtual long int get_csr_bus_addr();
        virtual long int get_csr_bus_wdata1();
        virtual long int get_csr_bus_wdata2();
        virtual long int get_csr_bus_rdata();
        virtual long int get_csr_bus_vestart();
        virtual void set_csr_bus_re(long int data);
        virtual void set_csr_bus_we(long int data);
        virtual void set_csr_bus_write_type(long int data);
        virtual void set_csr_bus_wstrb(long int data);
        virtual void set_csr_bus_addr(long int data);
        virtual void set_csr_bus_wdata1(long int data);
        virtual void set_csr_bus_wdata2(long int data);
        virtual void set_csr_bus_rdata(long int data);
        virtual void set_csr_bus_vestart(long int data);

        long int    BASE_ADDRESS    = 0x80000000;

    private:
        struct Peripherals_Bus
        {
            bool enable;
            uint8_t wstrb;
            uint32_t addr;
            uint32_t wdata;
            uint32_t rdata;
        } peripherals_bus;

        struct CSR_Bus
        {
            bool        re;
            bool        we;
            uint8_t     write_type;
            uint8_t     wstrb;
            uint16_t    addr;
            uint32_t    wdata1;
            uint32_t    wdata2;
            uint32_t    rdata;
            uint32_t    vestart;
        } csr_bus;  
};

#endif