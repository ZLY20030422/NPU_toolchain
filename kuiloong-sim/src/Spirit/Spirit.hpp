//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu                                                  //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       Spirit.hpp                                                  //
// Project Name:    Spirit                                                      //
// Language:        cpp                                                         //
//                                                                              //
// Description:     The header file of Spirit emulator                          //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#ifndef __SPIRIT_H__
#define __SPIRIT_H__

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <climits>
#include <string>
#include "Instructions.hpp"

namespace SPIRIT
{
    const int REGNUM            = 32;
    // const int INST_SRAM_SIZE    = 0x40000000>>2;
    // const int GLOBAL_SRAM_SIZE  = 0x10000000>>2;
    // const int STACK1_SRAM_SIZE  = 0x10000000>>2;
    // const int STACK2_SRAM_SIZE  = 0x10000000>>2;
}

class Spirit
{
    public:
        Spirit();
        ~Spirit();

        void emulator_init();
        void log_init(const char* log_file_path);
        void log_close();
        void log_printf(const char* format, ...);
        void emulate();
        long int get_current_pc();
        std::string get_current_instr();

		long int get_csr(long int addr);
        long int get_cpuregs(long int index);
        void set_instr(long int data_msb, long int data_lsb);

        long int get_peripherals_bus_enable();
        long int get_peripherals_bus_wstrb();
        long int get_peripherals_bus_addr();
        long int get_peripherals_bus_wdata();
        long int get_peripherals_bus_rdata();
        void set_peripherals_bus_enable(int data);
        void set_peripherals_bus_wstrb(int data);
        void set_peripherals_bus_addr(int data);
        void set_peripherals_bus_wdata(int data);
        void set_peripherals_bus_rdata(int data);

        long int get_csr_bus_re();
        long int get_csr_bus_we();
        long int get_csr_bus_write_type();
        long int get_csr_bus_wstrb();
        long int get_csr_bus_addr();
        long int get_csr_bus_wdata1();
        long int get_csr_bus_wdata2();
        long int get_csr_bus_rdata();
        long int get_csr_bus_vestart();
        void set_csr_bus_re(long int data);
        void set_csr_bus_we(long int data);
        void set_csr_bus_write_type(long int data);
        void set_csr_bus_wstrb(long int data);
        void set_csr_bus_addr(long int data);
        void set_csr_bus_wdata1(long int data);
        void set_csr_bus_wdata2(long int data);
        void set_csr_bus_rdata(long int data);
        void set_csr_bus_vestart(long int data);
        
        long int    INST_START_ADDR_INIT    = 0x00000000;
        long int    GLOBAL_START_ADDR_INIT  = 0x40000000;
        long int    STACK1_START_ADDR_INIT  = 0x50000000;
        long int    STACK2_START_ADDR_INIT  = 0x60000000;
        long int    UART_BASEADDR_INIT      = 0x80000000;
        bool        verbose;
        bool        log_enable;
        FILE*       log_file;
        long int    trap;
        bool        use_one_sram;
        //  1: ready to write peripherals
        //  2: ready to read peripherals
        //  3: finish writed peripherals
        //  4: ready to write and read csr bus
        //  5: finish writed csr bus
        long int    peripherals_req;

        uint32_t VEUSTATUS      = 0x100;
        uint32_t VEURADDR1      = 0x101;
        uint32_t VEURADDR2      = 0x102;
        uint32_t VEUWADDR       = 0x103;
        uint32_t VEUCFG         = 0x104;
        uint32_t VEUVLEN        = 0x105;
        uint32_t VEUMASK        = 0x106;
        uint32_t VEUDEBUG       = 0x107;
        uint32_t SAUINS1        = 0x200;
        uint32_t SAUINS2        = 0x202;
        uint32_t SAUINS3        = 0x204;
        uint32_t SAUINS4        = 0x206;

        uint32_t cpuregs [SPIRIT::REGNUM];
        uint32_t instr_sram_msb;
        uint32_t instr_sram_lsb;
        struct Spirit_Observe
        {
            uint32_t pc;
            uint32_t next_pc;
            uint32_t jump_pc;
            uint32_t pc_plus_len;
            uint32_t instr;
            uint32_t instr_raw;
            char* instr_name;
            bool is_rv32c;
            bool jump_valid;
            uint32_t load_store_addr;
            uint32_t jump_offset;
            uint32_t branch_offset;
            uint8_t rd;
            uint8_t rs1;
            uint8_t rs2;
            uint16_t csr_addr;
            uint32_t rs1_less_rs2_unsigned;
            uint32_t rs1_less_rs2_signed;
            uint32_t mem_addr;
            uint32_t mem_data;
            uint8_t mem_wstrb;
        } spirit_observe;

        struct Peripherals_Baseaddr
        {
            uint32_t UART_BASEADDR;
        } peripherals_baseaddr;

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

        struct CSR
        {
            uint64_t minstret;
            uint64_t mcycle;
        } csr;

        uint32_t cidu(uint32_t instr_raw);
        void make_sure_address_legal();
};

#endif