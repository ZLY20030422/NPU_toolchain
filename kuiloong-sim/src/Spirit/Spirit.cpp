//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu                                                  //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       Spirit.cpp                                                  //
// Project Name:    Spirit                                                      //
// Language:        cpp                                                         //
//                                                                              //
// Description:     The source file of Spirit emulator                          //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#include "Spirit.hpp"
using namespace SPIRIT;
Spirit::Spirit()
{
    this->log_enable = false;
    this->log_file = NULL;
}

Spirit::~Spirit()
{
    log_close();
}

void Spirit::log_init(const char* log_file_path)
{
    if (this->log_file != NULL) {
        fclose(this->log_file);
    }
    this->log_file = fopen(log_file_path, "w");
    if (this->log_file != NULL) {
        this->log_enable = true;
        log_printf("[LOG] Spirit emulator log initialized\n");
    } else {
        this->log_enable = false;
        fprintf(stderr, "[ERROR] Failed to open log file: %s\n", log_file_path);
    }
}

void Spirit::log_close()
{
    if (this->log_file != NULL) {
        log_printf("[LOG] Spirit emulator log closed\n");
        fclose(this->log_file);
        this->log_file = NULL;
    }
    this->log_enable = false;
}

void Spirit::log_printf(const char* format, ...)
{
    if (this->log_enable && this->log_file != NULL) {
        va_list args;
        va_start(args, format);
        vfprintf(this->log_file, format, args);
        va_end(args);
        fflush(this->log_file);  // 实时刷新，确保日志及时写入
    }
}

void Spirit::emulator_init()
{
    this->instr_sram_msb    = 0;
    this->instr_sram_lsb    = 0;
    this->spirit_observe.pc = this->INST_START_ADDR_INIT;
    this->spirit_observe.next_pc = this->INST_START_ADDR_INIT;
    this->spirit_observe.instr_name = "nop";
    this->cpuregs[0] = 0;
    this->trap = 0;
    this->peripherals_req = 0;
    this->peripherals_baseaddr.UART_BASEADDR = this->UART_BASEADDR_INIT;
	this->csr.mcycle = 0;
	this->csr.minstret = 0;
	log_printf("[INIT] Emulator initialized - PC: 0x%08x\n", this->spirit_observe.pc);
}

void Spirit::emulate()
{
    log_printf("[EMULATE] PC: 0x%08x, Instr: %s, peripherals_req: %ld\n", 
               this->spirit_observe.pc, this->spirit_observe.instr_name, this->peripherals_req);
    
    if (this->peripherals_req == 3) {
        // printf("peripherals_req: %d\n", this->peripherals_req);
        if (this->spirit_observe.instr_name == "lb") {
            log_printf("[LOAD] lb instruction - addr: 0x%08x\n", this->spirit_observe.mem_addr);
            if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
                this->spirit_observe.mem_data = (((this->peripherals_bus.rdata >> 7) & 0b1) << 31) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 30) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 29) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 28) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 27) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 26) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 25) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 24) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 23) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 22) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 21) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 20) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 19) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 18) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 17) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 16) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 15) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 14) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 13) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 12) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 11) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 10) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 9) //  1
                                                | (((this->peripherals_bus.rdata >> 7) & 0b1) << 8) //  1
                                                | (((this->peripherals_bus.rdata >> 0) & 0xFF) << 0); //  8
            }
            if ((this->spirit_observe.mem_addr & 0b11) == 0b01) {
                this->spirit_observe.mem_data = (((this->peripherals_bus.rdata >> 15) & 0b1) << 31) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 30) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 29) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 28) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 27) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 26) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 25) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 24) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 23) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 22) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 21) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 20) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 19) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 18) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 17) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 16) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 15) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 14) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 13) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 12) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 11) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 10) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 9) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 8) //  1
                                                | (((this->peripherals_bus.rdata >> 8) & 0xFF) << 0); //  8
            }
            if ((this->spirit_observe.mem_addr & 0b11) == 0b10) {
                    this->spirit_observe.mem_data = (((this->peripherals_bus.rdata >> 23) & 0b1) << 31) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 30) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 29) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 28) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 27) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 26) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 25) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 24) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 23) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 22) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 21) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 20) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 19) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 18) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 17) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 16) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 15) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 14) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 13) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 12) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 11) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 10) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 9) //  1
                                                    | (((this->peripherals_bus.rdata >> 23) & 0b1) << 8) //  1
                                                    | (((this->peripherals_bus.rdata >> 16) & 0xFF) << 0); //  8
            }
            if ((this->spirit_observe.mem_addr & 0b11) == 0b11) {
                this->spirit_observe.mem_data = (((this->peripherals_bus.rdata >> 31) & 0b1) << 31) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 30) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 29) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 28) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 27) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 26) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 25) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 24) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 23) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 22) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 21) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 20) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 19) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 18) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 17) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 16) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 15) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 14) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 13) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 12) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 11) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 10) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 9) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 8) //  1
                                                | (((this->peripherals_bus.rdata >> 24) & 0xFF) << 0); //  8
            }
            this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        } else if (this->spirit_observe.instr_name == "lh") {
            if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
                this->spirit_observe.mem_data = (((this->peripherals_bus.rdata >> 15) & 0b1) << 31) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 30) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 29) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 28) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 27) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 26) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 25) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 24) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 23) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 22) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 21) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 20) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 19) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 18) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 17) //  1
                                                | (((this->peripherals_bus.rdata >> 15) & 0b1) << 16) //  1
                                                | (((this->peripherals_bus.rdata >> 0) & 0xFFFF) << 0); //  16
            }
            if ((this->spirit_observe.mem_addr & 0b11) == 0b10) {
                this->spirit_observe.mem_data = (((this->peripherals_bus.rdata >> 31) & 0b1) << 31) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 30) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 29) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 28) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 27) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 26) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 25) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 24) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 23) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 22) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 21) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 20) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 19) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 18) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 17) //  1
                                                | (((this->peripherals_bus.rdata >> 31) & 0b1) << 16) //  1
                                                | (((this->peripherals_bus.rdata >> 16) & 0xFFFF) << 0); //  16
            }
            this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        } else if (this->spirit_observe.instr_name == "lbu") {
            if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
                this->spirit_observe.mem_data = ((0b0 & 0b1) << 31) //  1
                                                | ((0b0 & 0b1) << 30) //  1
                                                | ((0b0 & 0b1) << 29) //  1
                                                | ((0b0 & 0b1) << 28) //  1
                                                | ((0b0 & 0b1) << 27) //  1
                                                | ((0b0 & 0b1) << 26) //  1
                                                | ((0b0 & 0b1) << 25) //  1
                                                | ((0b0 & 0b1) << 24) //  1
                                                | ((0b0 & 0b1) << 23) //  1
                                                | ((0b0 & 0b1) << 22) //  1
                                                | ((0b0 & 0b1) << 21) //  1
                                                | ((0b0 & 0b1) << 20) //  1
                                                | ((0b0 & 0b1) << 19) //  1
                                                | ((0b0 & 0b1) << 18) //  1
                                                | ((0b0 & 0b1) << 17) //  1
                                                | ((0b0 & 0b1) << 16) //  1
                                                | ((0b0 & 0b1) << 15) //  1
                                                | ((0b0 & 0b1) << 14) //  1
                                                | ((0b0 & 0b1) << 13) //  1
                                                | ((0b0 & 0b1) << 12) //  1
                                                | ((0b0 & 0b1) << 11) //  1
                                                | ((0b0 & 0b1) << 10) //  1
                                                | ((0b0 & 0b1) << 9) //  1
                                                | ((0b0 & 0b1) << 8) //  1
                                                | (((this->peripherals_bus.rdata >> 0) & 0xFF) << 0); //  8
            }
            if ((this->spirit_observe.mem_addr & 0b11) == 0b01) {
                this->spirit_observe.mem_data = ((0b0 & 0b1) << 31) //  1
                                                | ((0b0 & 0b1) << 30) //  1
                                                | ((0b0 & 0b1) << 29) //  1
                                                | ((0b0 & 0b1) << 28) //  1
                                                | ((0b0 & 0b1) << 27) //  1
                                                | ((0b0 & 0b1) << 26) //  1
                                                | ((0b0 & 0b1) << 25) //  1
                                                | ((0b0 & 0b1) << 24) //  1
                                                | ((0b0 & 0b1) << 23) //  1
                                                | ((0b0 & 0b1) << 22) //  1
                                                | ((0b0 & 0b1) << 21) //  1
                                                | ((0b0 & 0b1) << 20) //  1
                                                | ((0b0 & 0b1) << 19) //  1
                                                | ((0b0 & 0b1) << 18) //  1
                                                | ((0b0 & 0b1) << 17) //  1
                                                | ((0b0 & 0b1) << 16) //  1
                                                | ((0b0 & 0b1) << 15) //  1
                                                | ((0b0 & 0b1) << 14) //  1
                                                | ((0b0 & 0b1) << 13) //  1
                                                | ((0b0 & 0b1) << 12) //  1
                                                | ((0b0 & 0b1) << 11) //  1
                                                | ((0b0 & 0b1) << 10) //  1
                                                | ((0b0 & 0b1) << 9) //  1
                                                | ((0b0 & 0b1) << 8) //  1
                                                | (((this->peripherals_bus.rdata >> 8) & 0xFF) << 0); //  8
            }
            if ((this->spirit_observe.mem_addr & 0b11) == 0b10) {
                this->spirit_observe.mem_data = ((0b0 & 0b1) << 31) //  1
                                                | ((0b0 & 0b1) << 30) //  1
                                                | ((0b0 & 0b1) << 29) //  1
                                                | ((0b0 & 0b1) << 28) //  1
                                                | ((0b0 & 0b1) << 27) //  1
                                                | ((0b0 & 0b1) << 26) //  1
                                                | ((0b0 & 0b1) << 25) //  1
                                                | ((0b0 & 0b1) << 24) //  1
                                                | ((0b0 & 0b1) << 23) //  1
                                                | ((0b0 & 0b1) << 22) //  1
                                                | ((0b0 & 0b1) << 21) //  1
                                                | ((0b0 & 0b1) << 20) //  1
                                                | ((0b0 & 0b1) << 19) //  1
                                                | ((0b0 & 0b1) << 18) //  1
                                                | ((0b0 & 0b1) << 17) //  1
                                                | ((0b0 & 0b1) << 16) //  1
                                                | ((0b0 & 0b1) << 15) //  1
                                                | ((0b0 & 0b1) << 14) //  1
                                                | ((0b0 & 0b1) << 13) //  1
                                                | ((0b0 & 0b1) << 12) //  1
                                                | ((0b0 & 0b1) << 11) //  1
                                                | ((0b0 & 0b1) << 10) //  1
                                                | ((0b0 & 0b1) << 9) //  1
                                                | ((0b0 & 0b1) << 8) //  1
                                                | (((this->peripherals_bus.rdata >> 16) & 0xFF) << 0); //  8
            }
            if ((this->spirit_observe.mem_addr & 0b11) == 0b11) {
                this->spirit_observe.mem_data = ((0b0 & 0b1) << 31) //  1
                                                | ((0b0 & 0b1) << 30) //  1
                                                | ((0b0 & 0b1) << 29) //  1
                                                | ((0b0 & 0b1) << 28) //  1
                                                | ((0b0 & 0b1) << 27) //  1
                                                | ((0b0 & 0b1) << 26) //  1
                                                | ((0b0 & 0b1) << 25) //  1
                                                | ((0b0 & 0b1) << 24) //  1
                                                | ((0b0 & 0b1) << 23) //  1
                                                | ((0b0 & 0b1) << 22) //  1
                                                | ((0b0 & 0b1) << 21) //  1
                                                | ((0b0 & 0b1) << 20) //  1
                                                | ((0b0 & 0b1) << 19) //  1
                                                | ((0b0 & 0b1) << 18) //  1
                                                | ((0b0 & 0b1) << 17) //  1
                                                | ((0b0 & 0b1) << 16) //  1
                                                | ((0b0 & 0b1) << 15) //  1
                                                | ((0b0 & 0b1) << 14) //  1
                                                | ((0b0 & 0b1) << 13) //  1
                                                | ((0b0 & 0b1) << 12) //  1
                                                | ((0b0 & 0b1) << 11) //  1
                                                | ((0b0 & 0b1) << 10) //  1
                                                | ((0b0 & 0b1) << 9) //  1
                                                | ((0b0 & 0b1) << 8) //  1
                                                | (((this->peripherals_bus.rdata >> 24) & 0xFF) << 0); //  8
            }
            this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        } else if (this->spirit_observe.instr_name == "lhu") {
            if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
                this->spirit_observe.mem_data = ((0b0 & 0b1) << 31) //  1
                                                | ((0b0 & 0b1) << 30) //  1
                                                | ((0b0 & 0b1) << 29) //  1
                                                | ((0b0 & 0b1) << 28) //  1
                                                | ((0b0 & 0b1) << 27) //  1
                                                | ((0b0 & 0b1) << 26) //  1
                                                | ((0b0 & 0b1) << 25) //  1
                                                | ((0b0 & 0b1) << 24) //  1
                                                | ((0b0 & 0b1) << 23) //  1
                                                | ((0b0 & 0b1) << 22) //  1
                                                | ((0b0 & 0b1) << 21) //  1
                                                | ((0b0 & 0b1) << 20) //  1
                                                | ((0b0 & 0b1) << 19) //  1
                                                | ((0b0 & 0b1) << 18) //  1
                                                | ((0b0 & 0b1) << 17) //  1
                                                | ((0b0 & 0b1) << 16) //  1
                                                | (((this->peripherals_bus.rdata >> 0) & 0xFFFF) << 0); //  16
            }
            if ((this->spirit_observe.mem_addr & 0b11) == 0b10) {
                this->spirit_observe.mem_data = ((0b0 & 0b1) << 31) //  1
                                                | ((0b0 & 0b1) << 30) //  1
                                                | ((0b0 & 0b1) << 29) //  1
                                                | ((0b0 & 0b1) << 28) //  1
                                                | ((0b0 & 0b1) << 27) //  1
                                                | ((0b0 & 0b1) << 26) //  1
                                                | ((0b0 & 0b1) << 25) //  1
                                                | ((0b0 & 0b1) << 24) //  1
                                                | ((0b0 & 0b1) << 23) //  1
                                                | ((0b0 & 0b1) << 22) //  1
                                                | ((0b0 & 0b1) << 21) //  1
                                                | ((0b0 & 0b1) << 20) //  1
                                                | ((0b0 & 0b1) << 19) //  1
                                                | ((0b0 & 0b1) << 18) //  1
                                                | ((0b0 & 0b1) << 17) //  1
                                                | ((0b0 & 0b1) << 16) //  1
                                                | (((this->peripherals_bus.rdata >> 16) & 0xFFFF) << 0); //  16
            }
            this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        } else if (this->spirit_observe.instr_name == "lw") {
            this->spirit_observe.mem_data = this->peripherals_bus.rdata;
            this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        }
        this->peripherals_req = 0;
        this->peripherals_bus.enable = 0;
        this->peripherals_bus.wstrb = 0;
        this->peripherals_bus.addr = 0;
        this->peripherals_bus.wdata = 0;
        this->peripherals_bus.rdata = 0;
        this->spirit_observe.mem_addr = 0;
        this->spirit_observe.mem_data = 0;
        this->spirit_observe.mem_wstrb = 0;

        if (this->verbose) {
            printf("===============================================================================================================================\n");
            printf("csr.minstret: %ld\n", this->csr.minstret);
            printf("csr.mcycle: %ld\n", this->csr.mcycle);
            printf("spirit_observe.pc: 0x%08x\n", this->spirit_observe.pc);
            printf("spirit_observe.next_pc: 0x%08x\n", this->spirit_observe.next_pc);
            printf("spirit_observe.jump_pc: 0x%08x\n", this->spirit_observe.jump_pc);
            printf("spirit_observe.pc_plus_len: 0x%08x\n", this->spirit_observe.pc_plus_len);
            printf("spirit_observe.instr: 0x%08x\n", this->spirit_observe.instr);
            printf("spirit_observe.instr_raw: 0x%08x\n", this->spirit_observe.instr_raw);
            printf("spirit_observe.instr_name: %s\n", this->spirit_observe.instr_name);
            printf("spirit_observe.is_rv32c: %d\n", this->spirit_observe.is_rv32c);
            printf("spirit_observe.jump_valid: %d\n", this->spirit_observe.jump_valid);
            printf("spirit_observe.load_store_addr: 0x%08x\n", this->spirit_observe.load_store_addr);
            printf("spirit_observe.jump_offset: 0x%08x\n", this->spirit_observe.jump_offset);
            printf("spirit_observe.branch_offset: 0x%08x\n", this->spirit_observe.branch_offset);
            printf("spirit_observe.rd: 0x%08x\n", this->spirit_observe.rd);
            printf("spirit_observe.rs1: 0x%08x\n", this->spirit_observe.rs1);
            printf("spirit_observe.rs2: 0x%08x\n", this->spirit_observe.rs2);
            printf("spirit_observe.csr_addr: 0x%08x\n", this->spirit_observe.csr_addr);
            printf("spirit_observe.rs1_less_rs2_unsigned: 0x%08x\n", this->spirit_observe.rs1_less_rs2_unsigned);
            printf("spirit_observe.rs1_less_rs2_signed: 0x%08x\n", this->spirit_observe.rs1_less_rs2_signed);
            printf("spirit_observe.mem_addr: 0x%08x\n", this->spirit_observe.mem_addr);
            printf("spirit_observe.mem_data: 0x%08x\n", this->spirit_observe.mem_data);
            printf("spirit_observe.mem_wstrb: 0x%08x\n", this->spirit_observe.mem_wstrb);
            for (int i=0; i<SPIRIT::REGNUM;++i) {
                printf("cpuregs[%d]: 0x%08x\n", i, this->cpuregs[i]);
            }
            printf("===============================================================================================================================\n");
            //  update counters
            this->csr.minstret++;
            this->csr.mcycle = this->csr.mcycle + 2;
            this->spirit_observe.pc = this->spirit_observe.next_pc;
        }
    } else if (this->peripherals_req == 5) {
        if (this->spirit_observe.instr_name == "vorcsr") {
            this->cpuregs[this->spirit_observe.rd] = get_csr_bus_rdata();
        } else if (this->spirit_observe.instr_name == "vandcsr") {
            this->cpuregs[this->spirit_observe.rd] = get_csr_bus_rdata();
        } else if (this->spirit_observe.instr_name == "vsetcsr") {
            this->cpuregs[this->spirit_observe.rd] = get_csr_bus_rdata();
        } else if (this->spirit_observe.instr_name == "vgetcsr") {
            this->cpuregs[this->spirit_observe.rd] = get_csr_bus_rdata();
        }
        this->cpuregs[0] = 0;

        this->peripherals_req = 0;
        this->peripherals_bus.enable = 0;
        this->peripherals_bus.wstrb = 0;
        this->peripherals_bus.addr = 0;
        this->peripherals_bus.wdata = 0;
        this->peripherals_bus.rdata = 0;
        this->spirit_observe.mem_addr = 0;
        this->spirit_observe.mem_data = 0;
        this->spirit_observe.mem_wstrb = 0;

        if (this->verbose) {
            printf("===============================================================================================================================\n");
            printf("csr.minstret: %ld\n", this->csr.minstret);
            printf("csr.mcycle: %ld\n", this->csr.mcycle);
            printf("spirit_observe.pc: 0x%08x\n", this->spirit_observe.pc);
            printf("spirit_observe.next_pc: 0x%08x\n", this->spirit_observe.next_pc);
            printf("spirit_observe.jump_pc: 0x%08x\n", this->spirit_observe.jump_pc);
            printf("spirit_observe.pc_plus_len: 0x%08x\n", this->spirit_observe.pc_plus_len);
            printf("spirit_observe.instr: 0x%08x\n", this->spirit_observe.instr);
            printf("spirit_observe.instr_raw: 0x%08x\n", this->spirit_observe.instr_raw);
            printf("spirit_observe.instr_name: %s\n", this->spirit_observe.instr_name);
            printf("spirit_observe.is_rv32c: %d\n", this->spirit_observe.is_rv32c);
            printf("spirit_observe.jump_valid: %d\n", this->spirit_observe.jump_valid);
            printf("spirit_observe.load_store_addr: 0x%08x\n", this->spirit_observe.load_store_addr);
            printf("spirit_observe.jump_offset: 0x%08x\n", this->spirit_observe.jump_offset);
            printf("spirit_observe.branch_offset: 0x%08x\n", this->spirit_observe.branch_offset);
            printf("spirit_observe.rd: 0x%08x\n", this->spirit_observe.rd);
            printf("spirit_observe.rs1: 0x%08x\n", this->spirit_observe.rs1);
            printf("spirit_observe.rs2: 0x%08x\n", this->spirit_observe.rs2);
            printf("spirit_observe.csr_addr: 0x%08x\n", this->spirit_observe.csr_addr);
            printf("spirit_observe.rs1_less_rs2_unsigned: 0x%08x\n", this->spirit_observe.rs1_less_rs2_unsigned);
            printf("spirit_observe.rs1_less_rs2_signed: 0x%08x\n", this->spirit_observe.rs1_less_rs2_signed);
            printf("spirit_observe.mem_addr: 0x%08x\n", this->spirit_observe.mem_addr);
            printf("spirit_observe.mem_data: 0x%08x\n", this->spirit_observe.mem_data);
            printf("spirit_observe.mem_wstrb: 0x%08x\n", this->spirit_observe.mem_wstrb);
            for (int i=0; i<SPIRIT::REGNUM;++i) {
                printf("cpuregs[%d]: 0x%08x\n", i, this->cpuregs[i]);
            }
            printf("===============================================================================================================================\n");
            //  update counters
            this->csr.minstret++;
            this->csr.mcycle = this->csr.mcycle + 2;;
            this->spirit_observe.pc = this->spirit_observe.next_pc;
        }
    }

    this->spirit_observe.instr_raw = this->instr_sram_lsb;
    this->spirit_observe.jump_valid = 0;
    if ((this->spirit_observe.pc & 0b11) == 0) {
        if (((this->spirit_observe.instr_raw & 0b11) != 0b11) && (this->spirit_observe.instr_raw != 0)) {
            this->spirit_observe.is_rv32c = 1;
            this->spirit_observe.pc_plus_len = 2;
            this->spirit_observe.instr = this->cidu(this->spirit_observe.instr_raw);
        } else {
            this->spirit_observe.is_rv32c = 0;
            this->spirit_observe.pc_plus_len = 4;
            this->spirit_observe.instr = this->spirit_observe.instr_raw;
        }
    } else {
        if ((((this->spirit_observe.instr_raw >> 16) & 0b11) != 0b11) && (this->spirit_observe.instr_raw != 0)) {
            this->spirit_observe.is_rv32c = 1;
            this->spirit_observe.pc_plus_len = 2;
            this->spirit_observe.instr = cidu(this->spirit_observe.instr_raw >> 16);
        } else {
            this->spirit_observe.is_rv32c = 0;
            this->spirit_observe.pc_plus_len = 4;
            this->spirit_observe.instr = ((this->instr_sram_msb & 0xFFFF) << 16) | (this->spirit_observe.instr_raw >> 16);
        }
    }
    this->spirit_observe.rs1 = (this->spirit_observe.instr >> 15) & 0x1F;
    this->spirit_observe.rs2 = (this->spirit_observe.instr >> 20) & 0x1F;
    this->spirit_observe.rd = (this->spirit_observe.instr >> 7) & 0x1F;
    this->spirit_observe.csr_addr = (this->spirit_observe.instr >> 20) & 0xFFF;
    this->spirit_observe.rs1_less_rs2_unsigned = this->cpuregs[this->spirit_observe.rs1] < this->cpuregs[this->spirit_observe.rs2];
    this->spirit_observe.rs1_less_rs2_signed = ((this->cpuregs[this->spirit_observe.rs1]>>31)&0b1) && (((~this->cpuregs[this->spirit_observe.rs2])>>31)&0b1) ? 0b1 :
                                                (((~this->cpuregs[this->spirit_observe.rs1])>>31)&0b1) && ((this->cpuregs[this->spirit_observe.rs2]>>31)&0b1) ? 0b0 : this->spirit_observe.rs1_less_rs2_unsigned;

    if (LUI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "lui";
        this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.instr & 0xFFFFF000;
    } else if (AUIPC(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "auipc";
        this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.pc + (this->spirit_observe.instr & 0xFFFFF000);
    } else if (JAL(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "jal";
        this->spirit_observe.jump_valid = 1;
        this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 12) & 0xFF) << 12) //  8
                        | (((this->spirit_observe.instr >> 20) & 0b1) << 11) //  1
                        | (((this->spirit_observe.instr >> 21) & 0x3FF) << 1) //  10
                        | ((0b0 & 0b1) << 0);  //  1
        this->spirit_observe.jump_pc = this->spirit_observe.pc + temp_offset;
    } else if (JALR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "jalr";
        this->spirit_observe.jump_valid = 1;
        this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->spirit_observe.jump_pc = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
    } else if (BEQ(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "beq";
        this->spirit_observe.jump_valid = 1;
        if (this->cpuregs[this->spirit_observe.rs1] == this->cpuregs[this->spirit_observe.rs2]) {
            uint32_t temp_offset;
            temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                            | (((this->spirit_observe.instr >> 7) & 0b1) << 11) //  1
                            | (((this->spirit_observe.instr >> 25) & 0x3F) << 5) //  6
                            | (((this->spirit_observe.instr >> 8) & 0xF) << 1) //  4
                            | ((0b0 & 0b1) << 0);  //  1
            this->spirit_observe.jump_pc = this->spirit_observe.pc + temp_offset;
        } else {
            this->spirit_observe.jump_pc = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
        }
    } else if (BNE(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "bne";
        this->spirit_observe.jump_valid = 1;
        if (this->cpuregs[this->spirit_observe.rs1] != this->cpuregs[this->spirit_observe.rs2]) {
            uint32_t temp_offset;
            temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                            | (((this->spirit_observe.instr >> 7) & 0b1) << 11) //  1
                            | (((this->spirit_observe.instr >> 25) & 0x3F) << 5) //  6
                            | (((this->spirit_observe.instr >> 8) & 0xF) << 1) //  4
                            | ((0b0 & 0b1) << 0);  //  1
            this->spirit_observe.jump_pc = this->spirit_observe.pc + temp_offset;
        } else {
            this->spirit_observe.jump_pc = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
        }
    } else if (BLT(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "blt";
        this->spirit_observe.jump_valid = 1;
        if (this->spirit_observe.rs1_less_rs2_signed) {
            uint32_t temp_offset;
            temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                            | (((this->spirit_observe.instr >> 7) & 0b1) << 11) //  1
                            | (((this->spirit_observe.instr >> 25) & 0x3F) << 5) //  6
                            | (((this->spirit_observe.instr >> 8) & 0xF) << 1) //  4
                            | ((0b0 & 0b1) << 0);  //  1
            this->spirit_observe.jump_pc = this->spirit_observe.pc + temp_offset;
        } else {
            this->spirit_observe.jump_pc = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
        }
    } else if (BGE(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "bge";
        this->spirit_observe.jump_valid = 1;
        if (!this->spirit_observe.rs1_less_rs2_signed) {
            uint32_t temp_offset;
            temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                            | (((this->spirit_observe.instr >> 7) & 0b1) << 11) //  1
                            | (((this->spirit_observe.instr >> 25) & 0x3F) << 5) //  6
                            | (((this->spirit_observe.instr >> 8) & 0xF) << 1) //  4
                            | ((0b0 & 0b1) << 0);  //  1
            this->spirit_observe.jump_pc = this->spirit_observe.pc + temp_offset;
        } else {
            this->spirit_observe.jump_pc = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
        }
    } else if (BLTU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "bltu";
        this->spirit_observe.jump_valid = 1;
        if (this->spirit_observe.rs1_less_rs2_unsigned) {
            uint32_t temp_offset;
            temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                            | (((this->spirit_observe.instr >> 7) & 0b1) << 11) //  1
                            | (((this->spirit_observe.instr >> 25) & 0x3F) << 5) //  6
                            | (((this->spirit_observe.instr >> 8) & 0xF) << 1) //  4
                            | ((0b0 & 0b1) << 0);  //  1
            this->spirit_observe.jump_pc = this->spirit_observe.pc + temp_offset;
        } else {
            this->spirit_observe.jump_pc = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
        }
    } else if (BGEU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "bgeu";
        this->spirit_observe.jump_valid = 1;
        if (!this->spirit_observe.rs1_less_rs2_unsigned) {
            uint32_t temp_offset;
            temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                            | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                            | (((this->spirit_observe.instr >> 7) & 0b1) << 11) //  1
                            | (((this->spirit_observe.instr >> 25) & 0x3F) << 5) //  6
                            | (((this->spirit_observe.instr >> 8) & 0xF) << 1) //  4
                            | ((0b0 & 0b1) << 0);  //  1
            this->spirit_observe.jump_pc = this->spirit_observe.pc + temp_offset;
        } else {
            this->spirit_observe.jump_pc = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
        }
    } else if (LB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "lb";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->spirit_observe.mem_addr   = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
        this->spirit_observe.mem_wstrb  = 0;

        this->peripherals_req = 2;
        this->peripherals_bus.enable    =   1;
        this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // if ((this->spirit_observe.mem_addr & 0xFF000000) == this->peripherals_baseaddr.UART_BASEADDR) {
        //     this->peripherals_req = 2;
        //     this->peripherals_bus.enable    =   1;
        //     this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        //     this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        //     this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        //     this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // } else {
        //     this->make_sure_address_legal();
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
        //         this->spirit_observe.mem_data = this->read_signed_7_0_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b01) {
        //         this->spirit_observe.mem_data = this->read_signed_15_8_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b10) {
        //             this->spirit_observe.mem_data = this->read_signed_23_16_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b11) {
        //         this->spirit_observe.mem_data = this->read_signed_31_24_bit_dsram();
        //     }
        //     this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        // }
    } else if (LH(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "lh";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->spirit_observe.mem_addr   = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
        this->spirit_observe.mem_wstrb  = 0;

        this->peripherals_req = 2;
        this->peripherals_bus.enable    =   1;
        this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // if ((this->spirit_observe.mem_addr & 0xFF000000) == this->peripherals_baseaddr.UART_BASEADDR) {
        //     this->peripherals_req = 2;
        //     this->peripherals_bus.enable    =   1;
        //     this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        //     this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        //     this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        //     this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // } else {
        //     this->make_sure_address_legal();
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
        //         this->spirit_observe.mem_data = this->read_signed_15_0_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b10) {
        //         this->spirit_observe.mem_data = this->read_signed_31_16_bit_dsram();
        //     }
        //     this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        // }
    } else if (LW(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "lw";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->spirit_observe.mem_addr = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
        this->spirit_observe.mem_wstrb = 0;

        this->peripherals_req = 2;
        this->peripherals_bus.enable    =   1;
        this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // if ((this->spirit_observe.mem_addr & 0xFF000000) == this->peripherals_baseaddr.UART_BASEADDR) {
        //     this->peripherals_req = 2;
        //     this->peripherals_bus.enable    =   1;
        //     this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        //     this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        //     this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        //     this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // } else {
        //     this->make_sure_address_legal();
        //     this->spirit_observe.mem_data = this->read_31_0_bit_dsram();
        //     this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        // }
    } else if (LBU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "lbu";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->spirit_observe.mem_addr   = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
        this->spirit_observe.mem_wstrb  = 0;

        this->peripherals_req = 2;
        this->peripherals_bus.enable    =   1;
        this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // if ((this->spirit_observe.mem_addr & 0xFF000000) == this->peripherals_baseaddr.UART_BASEADDR) {
        //     this->peripherals_req = 2;
        //     this->peripherals_bus.enable    =   1;
        //     this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        //     this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        //     this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        //     this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // } else {
        //     this->make_sure_address_legal();
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
        //         this->spirit_observe.mem_data = this->read_unsigned_7_0_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b01) {
        //         this->spirit_observe.mem_data = this->read_unsigned_15_8_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b10) {
        //         this->spirit_observe.mem_data = this->read_unsigned_23_16_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b11) {
        //         this->spirit_observe.mem_data = this->read_unsigned_31_24_bit_dsram();
        //     }
        //     this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        // }
    } else if (LHU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "lhu";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->spirit_observe.mem_addr = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
        this->spirit_observe.mem_wstrb  = 0;

        this->peripherals_req = 2;
        this->peripherals_bus.enable    =   1;
        this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // if ((this->spirit_observe.mem_addr & 0xFF000000) == this->peripherals_baseaddr.UART_BASEADDR) {
        //     this->peripherals_req = 2;
        //     this->peripherals_bus.enable    =   1;
        //     this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        //     this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        //     this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        //     this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // } else {
        //     this->make_sure_address_legal();
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
        //         this->spirit_observe.mem_data = this->read_unsigned_15_0_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b10) {
        //         this->spirit_observe.mem_data = this->read_unsigned_31_16_bit_dsram();
        //     }
        //     this->cpuregs[this->spirit_observe.rd] = this->spirit_observe.mem_data;
        // }
    } else if (SB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "sb";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 25) & 0x7F) << 5) //  7
                        | (((this->spirit_observe.instr >> 7) & 0x1F) << 0); //  5
        this->spirit_observe.mem_addr 	= this->cpuregs[this->spirit_observe.rs1] + temp_offset;
		int32_t temp_data 				= this->cpuregs[this->spirit_observe.rs2] & 0xFF; // Get the lower 8 bits of the data to be written
        this->spirit_observe.mem_data 	= temp_data | (temp_data << 8) | (temp_data << 16) | (temp_data << 24);
        this->spirit_observe.mem_wstrb 	= 0b1 << (this->spirit_observe.mem_addr & 0b11);

        this->peripherals_req = 1;
        this->peripherals_bus.enable    =   1;
        this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // if ((this->spirit_observe.mem_addr & 0xFF000000) == this->peripherals_baseaddr.UART_BASEADDR) {
        //     // printf("this->spirit_observe.pc: %x\n", this->spirit_observe.pc);
        //     // printf("this->spirit_observe.mem_addr1: %x\n", this->spirit_observe.mem_addr);
        //     this->peripherals_req = 1;
        //     this->peripherals_bus.enable    =   1;
        //     this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        //     this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        //     this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        //     this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // } else {
        //     // printf("this->spirit_observe.pc: %x\n", this->spirit_observe.pc);
        //     // printf("this->spirit_observe.mem_addr: %x\n", this->spirit_observe.mem_addr);
        //     this->make_sure_address_legal();
        //     if ((this->spirit_observe.mem_wstrb & 0b0001) == 0b0001) {
        //         this->write_7_0_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_wstrb & 0b0010) == 0b0010) {
        //         this->write_15_8_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_wstrb & 0b0100) == 0b0100) {
        //         this->write_23_16_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_wstrb & 0b1000) == 0b1000) {
        //         this->write_31_24_bit_dsram();
        //     }
        // }
    } else if (SH(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "sh";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 25) & 0x7F) << 5) //  7
                        | (((this->spirit_observe.instr >> 7) & 0x1F) << 0); //  5
        this->spirit_observe.mem_addr = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
		int32_t temp_data 				= this->cpuregs[this->spirit_observe.rs2] & 0xFFFF; // Get the lower 16 bits of the data to be written
        this->spirit_observe.mem_data 	= temp_data | (temp_data << 16);
        //  FIXED: 修复 sh 写入 bug
        if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
            this->spirit_observe.mem_wstrb = 0b0011;
        } else {
            this->spirit_observe.mem_wstrb = 0b1100;
        }

        this->peripherals_req = 1;
        this->peripherals_bus.enable    =   1;
        this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // if ((this->spirit_observe.mem_addr & 0xFF000000) == this->peripherals_baseaddr.UART_BASEADDR) {
        //     this->peripherals_req = 1;
        //     this->peripherals_bus.enable    =   1;
        //     this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        //     this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        //     this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        //     this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // } else {
        //     this->make_sure_address_legal();
        //     if ((this->spirit_observe.mem_addr & 0b11) == 0b00) {
        //         this->spirit_observe.mem_wstrb = 0b0011;
        //     } else {
        //         this->spirit_observe.mem_wstrb = 0b1100;
        //     }
        //     if ((this->spirit_observe.mem_wstrb & 0b0011) == 0b0011) {
        //         this->write_15_0_bit_dsram();
        //     }
        //     if ((this->spirit_observe.mem_wstrb & 0b1000) == 0b1100) {
        //         this->write_31_16_bit_dsram();
        //     }
        // }
    } else if (SW(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "sw";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 25) & 0x7F) << 5) //  7
                        | (((this->spirit_observe.instr >> 7) & 0x1F) << 0); //  5
        this->spirit_observe.mem_addr   = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
        this->spirit_observe.mem_data   = this->cpuregs[this->spirit_observe.rs2];
        this->spirit_observe.mem_wstrb  = 0b1111;

        this->peripherals_req = 1;
        this->peripherals_bus.enable    =   1;
        this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // if ((this->spirit_observe.mem_addr & 0xFF000000) == this->peripherals_baseaddr.UART_BASEADDR) {
        //     this->peripherals_req = 1;
        //     this->peripherals_bus.enable    =   1;
        //     this->peripherals_bus.wstrb     =   this->spirit_observe.mem_wstrb;
        //     this->peripherals_bus.addr      =   this->spirit_observe.mem_addr;
        //     this->peripherals_bus.wdata     =   this->spirit_observe.mem_data;
        //     this->peripherals_bus.rdata     =   this->spirit_observe.mem_data;
        // } else {
        //     this->make_sure_address_legal();
        //     this->write_31_0_bit_dsram();
        // }
    } else if (ADDI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "addi";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] + temp_offset;
    } else if (SLTI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "slti";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->cpuregs[this->spirit_observe.rd] = (int32_t)(this->cpuregs[this->spirit_observe.rs1]) < (int32_t)(temp_offset);
    } else if (SLTIU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "sltiu";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] < temp_offset;
    } else if (XORI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "xori";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] ^ temp_offset;
    } else if (ORI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "ori";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] | temp_offset;
    } else if (ANDI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "andi";
        uint32_t temp_offset;
        temp_offset =   (((this->spirit_observe.instr >> 31) & 0b1) << 31) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 30) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 29) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 28) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 27) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 26) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 25) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 24) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 23) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 22) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 21) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 20) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 19) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 18) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 17) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 16) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 15) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 14) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 13) //  1
                        | (((this->spirit_observe.instr >> 31) & 0b1) << 12) //  1
                        | (((this->spirit_observe.instr >> 20) & 0xFFF) << 0); //  12
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] & temp_offset;
    } else if (SLLI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "slli";
        uint32_t temp_offset;
        temp_offset = (((this->spirit_observe.instr >> 20) & 0x1F) << 0); //  5
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] << temp_offset;
    } else if (SRLI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "srli";
        uint32_t temp_offset;
        temp_offset = (((this->spirit_observe.instr >> 20) & 0x1F) << 0); //  5
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] >> temp_offset;
    } else if (SRAI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "srai";
        uint64_t rs1_extend;
        uint32_t temp_offset;
        rs1_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 63) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 62) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 61) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 60) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 59) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 58) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 57) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 56) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 55) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 54) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 53) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 52) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 51) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 50) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 49) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 48) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 47) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 46) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 45) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 44) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 43) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 42) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 41) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 40) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 39) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 38) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 37) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 36) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 35) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 34) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 33) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 32) //  1
                        | this->cpuregs[this->spirit_observe.rs1];  //  32
        temp_offset = (((this->spirit_observe.instr >> 20) & 0x1F) << 0); //  5
        this->cpuregs[this->spirit_observe.rd] = rs1_extend >> temp_offset;
    } else if (ADD(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "add";
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] + this->cpuregs[this->spirit_observe.rs2];
    } else if (SUB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "sub";
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] - this->cpuregs[this->spirit_observe.rs2];
    } else if (SLL(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "sll";
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] << (this->cpuregs[this->spirit_observe.rs2] & 0x1F);
    } else if (SLT(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "slt";
        this->cpuregs[this->spirit_observe.rd] = (int32_t)(this->cpuregs[this->spirit_observe.rs1]) < (int32_t)(this->cpuregs[this->spirit_observe.rs2]);
    } else if (SLTU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "sltu";
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] < this->cpuregs[this->spirit_observe.rs2];
    } else if (XOR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "xor";
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] ^ this->cpuregs[this->spirit_observe.rs2];
    } else if (SRL(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "srl";
        uint32_t temp_offset;
        temp_offset = (((this->cpuregs[this->spirit_observe.rs2]) & 0x1F) << 0); //  5
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] >> temp_offset;
    } else if (SRA(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "sra";
        uint64_t rs1_extend;
        uint32_t temp_offset;
        rs1_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 63) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 62) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 61) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 60) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 59) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 58) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 57) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 56) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 55) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 54) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 53) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 52) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 51) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 50) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 49) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 48) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 47) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 46) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 45) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 44) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 43) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 42) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 41) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 40) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 39) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 38) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 37) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 36) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 35) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 34) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 33) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 32) //  1
                        | this->cpuregs[this->spirit_observe.rs1];  //  32
        temp_offset = (((this->cpuregs[this->spirit_observe.rs2]) & 0x1F) << 0); //  5
        this->cpuregs[this->spirit_observe.rd] = rs1_extend >> temp_offset;
    } else if (OR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "or";
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] | this->cpuregs[this->spirit_observe.rs2];
    } else if (AND(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "and";
        this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1] & this->cpuregs[this->spirit_observe.rs2];
    } else if (FENCE(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "fence";
    } else if (FENCE_I(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "fence.i";
    } else if (ECALL(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "ecall";
    } else if (EBREAK(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "ebreak";
        printf("encounter ebreak %08x\n", this->spirit_observe.instr);
        this->trap = 1;
    } else if (CSRRW(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "csrrw";
		if (this->spirit_observe.csr_addr == 0xC00) {
            this->cpuregs[this->spirit_observe.rd] 	= this->csr.mcycle;
			this->csr.mcycle  						= this->cpuregs[this->spirit_observe.rs1];
        } else if (this->spirit_observe.csr_addr == 0xC02) {
            this->cpuregs[this->spirit_observe.rd] 	= this->csr.minstret;
			this->csr.minstret  					= this->cpuregs[this->spirit_observe.rs1];
        }
    } else if (CSRRS(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "csrrs";
        if (this->spirit_observe.csr_addr == 0xC00) {
            this->cpuregs[this->spirit_observe.rd] 	= this->csr.mcycle;
			this->csr.mcycle  						= this->cpuregs[this->spirit_observe.rs1] | this->csr.mcycle;
        } else if (this->spirit_observe.csr_addr == 0xC02) {
            this->cpuregs[this->spirit_observe.rd] 	= this->csr.minstret;
			this->csr.minstret  					= this->cpuregs[this->spirit_observe.rs1] | this->csr.minstret;
        }
    } else if (CSRRC(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "csrrc";
		if (this->spirit_observe.csr_addr == 0xC00) {
            this->cpuregs[this->spirit_observe.rd] 	= this->csr.mcycle;
			this->csr.mcycle  						= ~this->cpuregs[this->spirit_observe.rs1] & this->csr.mcycle;
        } else if (this->spirit_observe.csr_addr == 0xC02) {
            this->cpuregs[this->spirit_observe.rd] 	= this->csr.minstret;
			this->csr.minstret  					= ~this->cpuregs[this->spirit_observe.rs1] & this->csr.minstret;
        }
    } else if (CSRRWI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "csrrwi";
    } else if (CSRRSI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "csrrsi";
    } else if (CSRRCI(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "csrrci";
    } else if (MUL(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mul";
        this->cpuregs[this->spirit_observe.rd] = (int32_t)(this->cpuregs[this->spirit_observe.rs1]) * (int32_t)(this->cpuregs[this->spirit_observe.rs2]);
    } else if (MULH(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mulh";
        uint64_t rs1_extend;
        uint64_t rs2_extend;
        rs1_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 63) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 62) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 61) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 60) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 59) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 58) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 57) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 56) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 55) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 54) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 53) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 52) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 51) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 50) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 49) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 48) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 47) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 46) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 45) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 44) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 43) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 42) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 41) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 40) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 39) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 38) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 37) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 36) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 35) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 34) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 33) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 32) //  1
                        | this->cpuregs[this->spirit_observe.rs1];  //  32
        rs2_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 63) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 62) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 61) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 60) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 59) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 58) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 57) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 56) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 55) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 54) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 53) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 52) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 51) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 50) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 49) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 48) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 47) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 46) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 45) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 44) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 43) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 42) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 41) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 40) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 39) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 38) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 37) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 36) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 35) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 34) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 33) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 32) //  1
                        | this->cpuregs[this->spirit_observe.rs2];  //  32
        this->cpuregs[this->spirit_observe.rd] = ((int64_t)(rs1_extend) * (int64_t)(rs2_extend)) >> 32;
    } else if (MULHSU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mulhsu";
        uint64_t rs1_extend;
        uint64_t rs2_extend;
        rs1_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 63) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 62) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 61) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 60) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 59) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 58) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 57) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 56) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 55) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 54) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 53) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 52) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 51) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 50) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 49) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 48) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 47) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 46) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 45) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 44) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 43) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 42) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 41) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 40) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 39) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 38) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 37) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 36) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 35) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 34) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 33) //  1
                        | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 32) //  1
                        | this->cpuregs[this->spirit_observe.rs1];  //  32
        rs2_extend =    this->cpuregs[this->spirit_observe.rs2];
        this->cpuregs[this->spirit_observe.rd] = (rs1_extend * rs2_extend) >> 32;
    } else if (MULHU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mulhu";
        uint64_t rs1_extend;
        uint64_t rs2_extend;
        rs1_extend =    this->cpuregs[this->spirit_observe.rs1];
        rs2_extend =    this->cpuregs[this->spirit_observe.rs2];
        this->cpuregs[this->spirit_observe.rd] = (rs1_extend * rs2_extend) >> 32;
    } else if (DIV(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "div";
        if (this->cpuregs[this->spirit_observe.rs2] == 0) {
            this->cpuregs[this->spirit_observe.rd] = 0xFFFFFFFF;
        } else if ((this->cpuregs[this->spirit_observe.rs1] == 0x7FFFFFFF) && (this->cpuregs[this->spirit_observe.rs2] == 0xFFFFFFFF)) {
            this->cpuregs[this->spirit_observe.rd] = 0x7FFFFFFF;
        } else {
            uint64_t rs1_extend;
            uint64_t rs2_extend;
            rs1_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 63) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 62) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 61) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 60) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 59) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 58) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 57) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 56) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 55) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 54) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 53) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 52) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 51) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 50) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 49) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 48) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 47) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 46) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 45) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 44) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 43) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 42) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 41) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 40) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 39) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 38) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 37) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 36) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 35) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 34) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 33) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 32) //  1
                            | this->cpuregs[this->spirit_observe.rs1];  //  32
            rs2_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 63) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 62) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 61) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 60) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 59) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 58) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 57) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 56) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 55) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 54) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 53) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 52) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 51) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 50) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 49) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 48) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 47) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 46) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 45) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 44) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 43) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 42) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 41)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 40)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 39)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 38)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 37)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 36)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 35)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 34)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 33)//  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 32)//  1
                            | this->cpuregs[this->spirit_observe.rs2];  //  32
            this->cpuregs[this->spirit_observe.rd] = (int64_t)(rs1_extend) / (int64_t)(rs2_extend);
        }
    } else if (DIVU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "divu";
        if (this->cpuregs[this->spirit_observe.rs2] == 0) {
            this->cpuregs[this->spirit_observe.rd] = 0xFFFFFFFF;
        } else {
            uint64_t rs1_extend;
            uint64_t rs2_extend;
            rs1_extend =    this->cpuregs[this->spirit_observe.rs1];    //  32
            rs2_extend =    this->cpuregs[this->spirit_observe.rs2];    //  32
            this->cpuregs[this->spirit_observe.rd] = rs1_extend / rs2_extend;
        }
    } else if (REM(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "rem";
        if (this->cpuregs[this->spirit_observe.rs2] == 0) {
            this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1];
        } else if ((this->cpuregs[this->spirit_observe.rs1] == 0x7FFFFFFF) && (this->cpuregs[this->spirit_observe.rs2] == 0xFFFFFFFF)) {
            this->cpuregs[this->spirit_observe.rd] = 0x0;
        } else {
            uint64_t rs1_extend;
            uint64_t rs2_extend;
            rs1_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 63) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 62) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 61) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 60) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 59) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 58) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 57) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 56) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 55) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 54) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 53) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 52) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 51) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 50) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 49) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 48) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 47) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 46) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 45) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 44) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 43) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 42) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 41) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 40) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 39) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 38) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 37) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 36) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 35) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 34) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 33) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs1] >> 31) & 0b1) << 32) //  1
                            | this->cpuregs[this->spirit_observe.rs1];  //  32
            rs2_extend =    ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 63) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 62) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 61) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 60) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 59) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 58) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 57) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 56) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 55) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 54) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 53) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 52) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 51) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 50) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 49) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 48) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 47) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 46) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 45) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 44) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 43) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 42) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 41) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 40) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 39) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 38) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 37) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 36) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 35) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 34) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 33) //  1
                            | ((uint64_t)((this->cpuregs[this->spirit_observe.rs2] >> 31) & 0b1) << 32) //  1
                            | this->cpuregs[this->spirit_observe.rs2];  //  32
            this->cpuregs[this->spirit_observe.rd] = (int64_t)(rs1_extend) % (int64_t)(rs2_extend);
        }
    } else if (REMU(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "remu";
        if (this->cpuregs[this->spirit_observe.rs2] == 0) {
            this->cpuregs[this->spirit_observe.rd] = this->cpuregs[this->spirit_observe.rs1];
        } else {
            uint64_t rs1_extend;
            uint64_t rs2_extend;
            rs1_extend =    this->cpuregs[this->spirit_observe.rs1];    //  32
            rs2_extend =    this->cpuregs[this->spirit_observe.rs2];    //  32
            this->cpuregs[this->spirit_observe.rd] = rs1_extend % rs2_extend;
        }
    } else if (VORCSR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vorcsr";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(1);
        set_csr_bus_addr((this->spirit_observe.instr >> 20) & 0xFFF);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(0);
    } else if (VANDCSR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vandcsr";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr((this->spirit_observe.instr >> 20) & 0xFFF);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(0);
    } else if (VSETCSR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vsetcsr";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(0);
        set_csr_bus_addr((this->spirit_observe.instr >> 20) & 0xFFF);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(0);
    } else if (VGETCSR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vgetcsr";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(0);
        set_csr_bus_write_type(0);
        set_csr_bus_addr((this->spirit_observe.instr >> 20) & 0xFFF);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(0);
    } else if (VADD(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vadd";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 0); //  0
    } else if (VSUB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vsub";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 1); //  1
    } else if (VMIN(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vmin";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 2);   //  2
    } else if (VMAX(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vmax";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 3);   //  3
    } else if (VREDMIN(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vredmin";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 4);   //  4
    } else if (VREDMAX(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vredmax";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 5);   //  5
    } else if (VAND(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vand";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 6);    //  6
    } else if (VOR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vor";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 7);    //  7
    } else if (VXOR(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vxor";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 8);    //  8
    } else if (VSLIDEUP(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vslideup";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 9);    //  9
    } else if (VSLIDEDOWN(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vslidedown";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 10);    //  10
    } else if (VMV(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vmv";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 11);     //  11
    } else if (VSSRL(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vssrl";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 12);    //  12
    } else if (VSSRA(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vssra";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 13);    //  13
    } else if (VNCLIP(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vnclip";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 14);    //  14
    // } else if (VWREDSUM(this->spirit_observe.instr)) {
    //     this->spirit_observe.instr_name = "vwredsum";
    //     this->peripherals_req           = 4;
    //     set_csr_bus_re(1);
    //     set_csr_bus_we(1);
    //     set_csr_bus_write_type(3);
    //     set_csr_bus_addr(this->VEURADDR1);
    //     set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
    //     set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
    //     set_csr_bus_vestart(0b1 << 15);    //  15
    } else if (VREDSUM(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vredsum";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 16);   //  16
    } else if (VCOMPRESS(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vcompress";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 17);   //  17
    } else if (VMAC(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vmac";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 18); //  18
    // } else if (VMADD(this->spirit_observe.instr)) {     //  override rd
    //     this->spirit_observe.instr_name = "vmadd";
    //     this->peripherals_req           = 4;
    //     set_csr_bus_re(1);
    //     set_csr_bus_we(1);
    //     set_csr_bus_write_type(3);
    //     set_csr_bus_addr(this->VEURADDR1);
    //     set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
    //     set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
    //     set_csr_bus_vestart(0b1 << 19);   //  19
    } else if (VMUL(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "vmul";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(3);
        set_csr_bus_addr(this->VEURADDR1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0b1 << 20);   //  20
    // } else if (VMULHSU(this->spirit_observe.instr)) {
    //     this->spirit_observe.instr_name = "vmulhsu";
    //     this->peripherals_req           = 4;
    //     set_csr_bus_re(1);
    //     set_csr_bus_we(1);
    //     set_csr_bus_write_type(3);
    //     set_csr_bus_addr(this->VEURADDR1);
    //     set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
    //     set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
    //     set_csr_bus_vestart(0b1 << 21);   //  21
    // } else if (VMULH(this->spirit_observe.instr)) {
    //     this->spirit_observe.instr_name = "vmulh";
    //     this->peripherals_req           = 4;
    //     set_csr_bus_re(1);
    //     set_csr_bus_we(1);
    //     set_csr_bus_write_type(3);
    //     set_csr_bus_addr(this->VEURADDR1);
    //     set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
    //     set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
    //     set_csr_bus_vestart(0b1 << 22);   //  22
    } else if (MSETINS1(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "msetins1";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(1);
        set_csr_bus_addr(this->SAUINS1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MGETINS1LSB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mgetins1lsb";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr(this->SAUINS1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MGETINS1MSB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mgetins1msb";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr(this->SAUINS1+1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MSETINS2(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "msetins2";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(1);
        set_csr_bus_addr(this->SAUINS2);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MGETINS2LSB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mgetins2lsb";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr(this->SAUINS2);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MGETINS2MSB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mgetins2msb";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr(this->SAUINS2+1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MSETINS3(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "msetins3";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(1);
        set_csr_bus_addr(this->SAUINS3);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MGETINS3LSB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mgetins3lsb";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr(this->SAUINS3);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MGETINS3MSB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mgetins3msb";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr(this->SAUINS3+1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MSETINS4(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "msetins4";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(1);
        set_csr_bus_addr(this->SAUINS4);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MGETINS4LSB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mgetins4lsb";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr(this->SAUINS4);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    } else if (MGETINS4MSB(this->spirit_observe.instr)) {
        this->spirit_observe.instr_name = "mgetins4msb";
        this->peripherals_req           = 4;
        set_csr_bus_re(1);
        set_csr_bus_we(1);
        set_csr_bus_write_type(2);
        set_csr_bus_addr(this->SAUINS4+1);
        set_csr_bus_wdata1(this->cpuregs[this->spirit_observe.rs1]);
        set_csr_bus_wdata2(this->cpuregs[this->spirit_observe.rs2]);
        set_csr_bus_vestart(0);
    }

    // if ((JAL(this->spirit_observe.instr) == 0) &&
    //     (JALR(this->spirit_observe.instr) == 0) &&
    //     (BEQ(this->spirit_observe.instr) == 0) &&
    //     (BNE(this->spirit_observe.instr) == 0) &&
    //     (BLT(this->spirit_observe.instr) == 0) &&
    //     (BGE(this->spirit_observe.instr) == 0) &&
    //     (BLTU(this->spirit_observe.instr) == 0) &&
    //     (BGEU(this->spirit_observe.instr) == 0) &&
    //     (SB(this->spirit_observe.instr) == 0) &&
    //     (SH(this->spirit_observe.instr) == 0) &&
    //     (SW(this->spirit_observe.instr) == 0) &&
    //     (EBREAK(this->spirit_observe.instr) == 0)
    // ) {

    // }

    this->cpuregs[0] = 0;
    
    if (!this->spirit_observe.jump_valid) {
        this->spirit_observe.next_pc = this->spirit_observe.pc + this->spirit_observe.pc_plus_len;
    } else {
        log_printf("[JUMP] PC: 0x%08x -> 0x%08x (Instr: %s)\n", 
                   this->spirit_observe.pc, this->spirit_observe.jump_pc, this->spirit_observe.instr_name);
        this->spirit_observe.next_pc = this->spirit_observe.jump_pc;
    }
    if (this->verbose && (this->peripherals_req == 0)) {
        printf("===============================================================================================================================\n");
        printf("csr.minstret: %ld\n", this->csr.minstret);
        printf("csr.mcycle: %ld\n", this->csr.mcycle);
        printf("spirit_observe.pc: 0x%08x\n", this->spirit_observe.pc);
        printf("spirit_observe.next_pc: 0x%08x\n", this->spirit_observe.next_pc);
        printf("spirit_observe.jump_pc: 0x%08x\n", this->spirit_observe.jump_pc);
        printf("spirit_observe.pc_plus_len: 0x%08x\n", this->spirit_observe.pc_plus_len);
        printf("spirit_observe.instr: 0x%08x\n", this->spirit_observe.instr);
        printf("spirit_observe.instr_raw: 0x%08x\n", this->spirit_observe.instr_raw);
        printf("spirit_observe.instr_name: %s\n", this->spirit_observe.instr_name);
        printf("spirit_observe.is_rv32c: %d\n", this->spirit_observe.is_rv32c);
        printf("spirit_observe.jump_valid: %d\n", this->spirit_observe.jump_valid);
        printf("spirit_observe.load_store_addr: 0x%08x\n", this->spirit_observe.load_store_addr);
        printf("spirit_observe.jump_offset: 0x%08x\n", this->spirit_observe.jump_offset);
        printf("spirit_observe.branch_offset: 0x%08x\n", this->spirit_observe.branch_offset);
        printf("spirit_observe.rd: 0x%08x\n", this->spirit_observe.rd);
        printf("spirit_observe.rs1: 0x%08x\n", this->spirit_observe.rs1);
        printf("spirit_observe.rs2: 0x%08x\n", this->spirit_observe.rs2);
        printf("spirit_observe.csr_addr: 0x%08x\n", this->spirit_observe.csr_addr);
        printf("spirit_observe.rs1_less_rs2_unsigned: 0x%08x\n", this->spirit_observe.rs1_less_rs2_unsigned);
        printf("spirit_observe.rs1_less_rs2_signed: 0x%08x\n", this->spirit_observe.rs1_less_rs2_signed);
        printf("spirit_observe.mem_addr: 0x%08x\n", this->spirit_observe.mem_addr);
        printf("spirit_observe.mem_data: 0x%08x\n", this->spirit_observe.mem_data);
        printf("spirit_observe.mem_wstrb: 0x%08x\n", this->spirit_observe.mem_wstrb);
        for (int i=0; i<SPIRIT::REGNUM;++i) {
            printf("cpuregs[%d]: 0x%08x\n", i, this->cpuregs[i]);
        }
        printf("===============================================================================================================================\n");
        //  update counters
        this->csr.minstret++;
        this->csr.mcycle = this->csr.mcycle + 2;;
        this->spirit_observe.pc = this->spirit_observe.next_pc;
    } else if (this->verbose == 0) {
        //  update counters
        this->csr.minstret++;
        this->csr.mcycle = this->csr.mcycle + 2;;
        this->spirit_observe.pc = this->spirit_observe.next_pc;
    }
}

uint32_t Spirit::cidu(uint32_t instr_raw) {
    uint32_t instr;
    if (C_ADDI4SPN(instr_raw)) {
        instr   =   (((instr_raw >> 7) & 0b1111) << 26) //  4
                    | (((instr_raw >> 11) & 0b11) << 24)    //  2
                    | (((instr_raw >> 5) & 0b1) << 23)  //  1
                    | (((instr_raw >> 6) & 0b1) << 22)    //  1
                    | ((0b00 & 0b11) << 20)  //  2
                    | ((0x02 & 0b11111) << 15)  //  5
                    | ((0b000 & 0b111) << 12) //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 2) & 0b111) << 7) //  3
                    | OPCODE_OPIMM;  // 7
    } else if (C_LW(instr_raw)) {
        instr   =   (((instr_raw >> 5) & 0b1) << 26) //  1
                    | (((instr_raw >> 10) & 0b111) << 23)    //  2
                    | (((instr_raw >> 6) & 0b1) << 22)  //  1
                    | ((0b00 & 0b11) << 20)  //  2
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15)    //  3
                    | ((0b010 & 0b111) << 12) //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 2) & 0b111) << 7) //  3
                    | OPCODE_LOAD;  // 7
    } else if (C_SW(instr_raw)) {
        instr   =   (((instr_raw >> 5) & 0b1) << 26) //  1
                    | (((instr_raw >> 12) & 0b1) << 25)    //  1
                    | ((0b01 & 0b11) << 23)  //  2
                    | (((instr_raw >> 2) & 0b111) << 20)    //  3
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15)    //  3
                    | ((0b010 & 0b111) << 12)  //  3
                    | (((instr_raw >> 10) & 0b11) << 10)    //  2
                    | (((instr_raw >> 6) & 0b1) << 9)  //  1
                    | ((0b00 & 0b11) << 7)  //  2
                    | OPCODE_STORE;  // 7
    } else if (C_ADDI(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 12) & 0b1) << 30) //  1
                    | (((instr_raw >> 12) & 0b1) << 29) //  1
                    | (((instr_raw >> 12) & 0b1) << 28) //  1
                    | (((instr_raw >> 12) & 0b1) << 27) //  1
                    | (((instr_raw >> 12) & 0b1) << 26) //  1
                    | (((instr_raw >> 12) & 0b1) << 25)    //  1
                    | (((instr_raw >> 2) & 0b11111) << 20)    //  5
                    | (((instr_raw >> 7) & 0b11111) << 15)    //  5
                    | ((0b000 & 0b111) << 12)  //  3
                    | (((instr_raw >> 7) & 0b11111) << 7)  //  5
                    | OPCODE_OPIMM;  // 7
    } else if (C_JAL(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 8) & 0b1) << 30) //  1
                    | (((instr_raw >> 9) & 0b11) << 28) //  2
                    | (((instr_raw >> 6) & 0b1) << 27) //  1
                    | (((instr_raw >> 7) & 0b1) << 26) //  1
                    | (((instr_raw >> 2) & 0b1) << 25) //  1
                    | (((instr_raw >> 11) & 0b1) << 24)    //  1
                    | (((instr_raw >> 3) & 0b111) << 21)    //  3
                    | (((instr_raw >> 12) & 0b1) << 20)    //  1
                    | (((instr_raw >> 12) & 0b1) << 19)    //  1
                    | (((instr_raw >> 12) & 0b1) << 18)    //  1
                    | (((instr_raw >> 12) & 0b1) << 17)    //  1
                    | (((instr_raw >> 12) & 0b1) << 16)    //  1
                    | (((instr_raw >> 12) & 0b1) << 15)    //  1
                    | (((instr_raw >> 12) & 0b1) << 14)    //  1
                    | (((instr_raw >> 12) & 0b1) << 13)    //  1
                    | (((instr_raw >> 12) & 0b1) << 12)    //  1
                    | ((0b0000 & 0b1111) << 8)  //  4
                    | ((((~instr_raw) >> 15) & 0b1) << 7)  //  1
                    | OPCODE_JAL;  // 7
    } else if (C_J(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 8) & 0b1) << 30) //  1
                    | (((instr_raw >> 9) & 0b11) << 28) //  2
                    | (((instr_raw >> 6) & 0b1) << 27) //  1
                    | (((instr_raw >> 7) & 0b1) << 26) //  1
                    | (((instr_raw >> 2) & 0b1) << 25) //  1
                    | (((instr_raw >> 11) & 0b1) << 24)    //  1
                    | (((instr_raw >> 3) & 0b111) << 21)    //  3
                    | (((instr_raw >> 12) & 0b1) << 20)    //  1
                    | (((instr_raw >> 12) & 0b1) << 19)    //  1
                    | (((instr_raw >> 12) & 0b1) << 18)    //  1
                    | (((instr_raw >> 12) & 0b1) << 17)    //  1
                    | (((instr_raw >> 12) & 0b1) << 16)    //  1
                    | (((instr_raw >> 12) & 0b1) << 15)    //  1
                    | (((instr_raw >> 12) & 0b1) << 14)    //  1
                    | (((instr_raw >> 12) & 0b1) << 13)    //  1
                    | (((instr_raw >> 12) & 0b1) << 12)    //  1
                    | ((0b0000 & 0b1111) << 8)  //  4
                    | ((((~instr_raw) >> 15) & 0b1) << 7)  //  1
                    | OPCODE_JAL;  // 7
    } else if (C_LI(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 12) & 0b1) << 30) //  1
                    | (((instr_raw >> 12) & 0b1) << 29) //  1
                    | (((instr_raw >> 12) & 0b1) << 28) //  1
                    | (((instr_raw >> 12) & 0b1) << 27) //  1
                    | (((instr_raw >> 12) & 0b1) << 26) //  1
                    | (((instr_raw >> 12) & 0b1) << 25) //  1
                    | (((instr_raw >> 2) & 0b11111) << 20) //  5
                    | ((0b00000 & 0b11111) << 15)  //  5
                    | ((0b000 & 0b111) << 12)  //  3
                    | (((instr_raw >> 7) & 0b11111) << 7) //  5
                    | OPCODE_OPIMM;  // 7
    } else if (C_ADDI16SP(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 12) & 0b1) << 30) //  1
                    | (((instr_raw >> 12) & 0b1) << 29) //  1
                    | (((instr_raw >> 3) & 0b11) << 27) //  2
                    | (((instr_raw >> 5) & 0b1) << 26) //  1
                    | (((instr_raw >> 2) & 0b1) << 25) //  1
                    | (((instr_raw >> 6) & 0b1) << 24) //  1
                    | ((0b0000 & 0b1111) << 20)  //  4
                    | ((0x02 & 0b11111) << 15)  //  5
                    | ((0b000 & 0b111) << 12)  //  3
                    | ((0x02 & 0b11111) << 7)  //  5
                    | OPCODE_OPIMM;  // 7
    } else if (C_LUI(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 12) & 0b1) << 30) //  1
                    | (((instr_raw >> 12) & 0b1) << 29) //  1
                    | (((instr_raw >> 12) & 0b1) << 28) //  1
                    | (((instr_raw >> 12) & 0b1) << 27) //  1
                    | (((instr_raw >> 12) & 0b1) << 26) //  1
                    | (((instr_raw >> 12) & 0b1) << 25) //  1
                    | (((instr_raw >> 12) & 0b1) << 24) //  1
                    | (((instr_raw >> 12) & 0b1) << 23) //  1
                    | (((instr_raw >> 12) & 0b1) << 22) //  1
                    | (((instr_raw >> 12) & 0b1) << 21) //  1
                    | (((instr_raw >> 12) & 0b1) << 20) //  1
                    | (((instr_raw >> 12) & 0b1) << 19) //  1
                    | (((instr_raw >> 12) & 0b1) << 18) //  1
                    | (((instr_raw >> 12) & 0b1) << 17) //  1
                    | (((instr_raw >> 2) & 0b11111) << 12) //  5
                    | (((instr_raw >> 7) & 0b11111) << 7) //  5
                    | OPCODE_LUI;  // 7
    } else if (C_SRLI(instr_raw)) {
        instr   =   ((0b0 & 0b1) << 31)  //  1
                    | (((instr_raw >> 10) & 0b1) << 30) //  1
                    | ((0b00000 & 0b11111) << 25)  //  5
                    | (((instr_raw >> 2) & 0b11111) << 20) //  5
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b101 & 0b111) << 12)  //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 7) & 0b111) << 7) //  3
                    | OPCODE_OPIMM;  // 7
    } else if (C_SRAI(instr_raw)) {
        instr   =   ((0b0 & 0b1) << 31)  //  1
                    | (((instr_raw >> 10) & 0b1) << 30) //  1
                    | ((0b00000 & 0b11111) << 25)  //  5
                    | (((instr_raw >> 2) & 0b11111) << 20) //  5
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b101 & 0b111) << 12)  //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 7) & 0b111) << 7) //  3
                    | OPCODE_OPIMM;  // 7
    } else if (C_ANDI(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 12) & 0b1) << 30) //  1
                    | (((instr_raw >> 12) & 0b1) << 29) //  1
                    | (((instr_raw >> 12) & 0b1) << 28) //  1
                    | (((instr_raw >> 12) & 0b1) << 27) //  1
                    | (((instr_raw >> 12) & 0b1) << 26) //  1
                    | (((instr_raw >> 12) & 0b1) << 25) //  1
                    | (((instr_raw >> 2) & 0b11111) << 20) //  5
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b111 & 0b111) << 12)  //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 7) & 0b111) << 7) //  3
                    | OPCODE_OPIMM;  // 7
    } else if (C_SUB(instr_raw)) {
        instr   =   ((0b01 & 0b11) << 30)  //  2
                    | ((0b00000 & 0b11111) << 25)  //  5
                    | ((0b01 & 0b11) << 23)  //  2
                    | (((instr_raw >> 2) & 0b111) << 20) //  3
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b000 & 0b111) << 12)  //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 7) & 0b111) << 7) //  3
                    | OPCODE_OP;  // 7
    } else if (C_XOR(instr_raw)) {
        instr   =   ((0x0 & 0x7F) << 25)  //  7
                    | ((0b01 & 0b11) << 23)  //  2
                    | (((instr_raw >> 2) & 0b111) << 20) //  3
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b100 & 0b111) << 12)  //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 7) & 0b111) << 7) //  3
                    | OPCODE_OP;  // 7
    } else if (C_OR(instr_raw)) {
        instr   =   ((0x0 & 0x7F) << 25)  //  7
                    | ((0b01 & 0b11) << 23)  //  2
                    | (((instr_raw >> 2) & 0b111) << 20) //  3
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b110 & 0b111) << 12)  //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 7) & 0b111) << 7) //  3
                    | OPCODE_OP;  // 7
    } else if (C_AND(instr_raw)) {
        instr   =   ((0x0 & 0x7F) << 25)  //  7
                    | ((0b01 & 0b11) << 23)  //  2
                    | (((instr_raw >> 2) & 0b111) << 20) //  3
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b111 & 0b111) << 12)  //  3
                    | ((0b01 & 0b11) << 10)  //  2
                    | (((instr_raw >> 7) & 0b111) << 7) //  3
                    | OPCODE_OP;  // 7
    } else if (C_BEQZ(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 12) & 0b1) << 30) //  1
                    | (((instr_raw >> 12) & 0b1) << 29) //  1
                    | (((instr_raw >> 12) & 0b1) << 28) //  1
                    | (((instr_raw >> 5) & 0b11) << 26) //  2
                    | (((instr_raw >> 2) & 0b1) << 25) //  1
                    | ((0b00000 & 0b11111) << 20)  //  5
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b00 & 0b11) << 13)  //  2
                    | (((instr_raw >> 13) & 0b1) << 12) //  1
                    | (((instr_raw >> 10) & 0b11) << 10) //  2
                    | (((instr_raw >> 3) & 0b11) << 8) //  2
                    | (((instr_raw >> 12) & 0b1) << 7) //  1
                    | OPCODE_BRANCH;  // 7
    } else if (C_BNEZ(instr_raw)) {
        instr   =   (((instr_raw >> 12) & 0b1) << 31) //  1
                    | (((instr_raw >> 12) & 0b1) << 30) //  1
                    | (((instr_raw >> 12) & 0b1) << 29) //  1
                    | (((instr_raw >> 12) & 0b1) << 28) //  1
                    | (((instr_raw >> 5) & 0b11) << 26) //  2
                    | (((instr_raw >> 2) & 0b1) << 25) //  1
                    | ((0b00000 & 0b11111) << 20)  //  5
                    | ((0b01 & 0b11) << 18)  //  2
                    | (((instr_raw >> 7) & 0b111) << 15) //  3
                    | ((0b00 & 0b11) << 13)  //  2
                    | (((instr_raw >> 13) & 0b1) << 12) //  1
                    | (((instr_raw >> 10) & 0b11) << 10) //  2
                    | (((instr_raw >> 3) & 0b11) << 8) //  2
                    | (((instr_raw >> 12) & 0b1) << 7) //  1
                    | OPCODE_BRANCH;  // 7
    } else if (C_SLLI(instr_raw)) {
        instr   =   ((0x00 & 0x7F) << 25)  //  7
                    | (((instr_raw >> 2) & 0b11111) << 20) //  5
                    | (((instr_raw >> 7) & 0b11111) << 15) //  5
                    | ((0b001 & 0b111) << 12)  //  3
                    | (((instr_raw >> 7) & 0b11111) << 7) //  5
                    | OPCODE_OPIMM;  // 7
    } else if (C_LWSP(instr_raw)) {
        instr   =   ((0x0 & 0xF) << 28)  //  4
                    | (((instr_raw >> 2) & 0b11) << 26) //  2
                    | (((instr_raw >> 12) & 0b1) << 25) //  1
                    | (((instr_raw >> 4) & 0b111) << 22) //  3
                    | ((0b00 & 0b11) << 20)  //  2
                    | ((0x02 & 0b11111) << 15)  //  5
                    | ((0b010 & 0b111) << 12)  //  3
                    | (((instr_raw >> 7) & 0b11111) << 7) //  5
                    | OPCODE_LOAD;  // 7
    } else if (C_JR(instr_raw)) {
        instr   =   ((0x000 & 0xFFF) << 20)  //  12
                    | (((instr_raw >> 7) & 0b11111) << 15) //  5
                    | ((0b000 & 0b111) << 12)  //  3
                    | ((0x00 & 0b11111) << 7)  //  5
                    | OPCODE_JALR;  // 7
    } else if (C_MV(instr_raw)) {
        instr   =   ((0x00 & 0x7F) << 25)  //  7
                    | (((instr_raw >> 2) & 0b11111) << 20) //  5
                    | ((0b00000 & 0b11111) << 15)  //  5
                    | ((0b000 & 0b111) << 12)  //  3
                    | (((instr_raw >> 7) & 0b11111) << 7) //  5
                    | OPCODE_OP;  // 7
    } else if (C_EBREAK(instr_raw)) {
        instr   =   0x00100073;
    } else if (C_JALR(instr_raw)) {
        instr   =   ((0x000 & 0xFFF) << 20)  //  12
                    | (((instr_raw >> 7) & 0b11111) << 15) //  5
                    | ((0b000 & 0b111) << 12)  //  3
                    | ((0x01 & 0b11111) << 7)  //  5
                    | OPCODE_JALR;  // 7
    } else if (C_ADD(instr_raw)) {
        instr   =   ((0x00 & 0x7F) << 25)  //  7
                    | (((instr_raw >> 2) & 0b11111) << 20) //  5
                    | (((instr_raw >> 7) & 0b11111) << 15) //  5
                    | ((0b000 & 0b111) << 12)  //  3
                    | (((instr_raw >> 7) & 0b11111) << 7) //  5
                    | OPCODE_OP;  // 7
    } else if (C_SWSP(instr_raw)) {
        instr   =   ((0x0 & 0xF) << 28)  //  4
                    | (((instr_raw >> 7) & 0b11) << 26) //  2
                    | (((instr_raw >> 12) & 0b1) << 25) //  1
                    | (((instr_raw >> 2) & 0b11111) << 20) //  5
                    | ((0x02 & 0b11111) << 15)  //  5
                    | ((0b010 & 0b111) << 12)  //  3
                    | (((instr_raw >> 9) & 0b111) << 9) //  3
                    | ((0b00 & 0b11) << 7)  //  2
                    | OPCODE_STORE;  // 7
    } else {
        instr   =   instr_raw;
    }

    return instr;
}

long int Spirit::get_current_pc()
{
    return this->spirit_observe.pc;
}

std::string Spirit::get_current_instr()
{
    return this->spirit_observe.instr_name;
}


long int Spirit::get_peripherals_bus_enable()
{
    return this->peripherals_bus.enable;
}

long int Spirit::get_peripherals_bus_wstrb()
{
    return this->peripherals_bus.wstrb;
}

long int Spirit::get_peripherals_bus_addr()
{
    return this->peripherals_bus.addr;
}

long int Spirit::get_peripherals_bus_wdata()
{
    return this->peripherals_bus.wdata;
}

long int Spirit::get_peripherals_bus_rdata()
{
    return this->peripherals_bus.rdata;
}

void Spirit::set_peripherals_bus_enable(int data)
{
    this->peripherals_bus.enable = data;
}

void Spirit::set_peripherals_bus_wstrb(int data)
{
    this->peripherals_bus.wstrb = data;
}

void Spirit::set_peripherals_bus_addr(int data)
{
    this->peripherals_bus.addr = data;
}

void Spirit::set_peripherals_bus_wdata(int data)
{
    this->peripherals_bus.wdata = data;
}

void Spirit::set_peripherals_bus_rdata(int data)
{
    this->peripherals_bus.rdata = data;
}

long int Spirit::get_csr_bus_re()
{
    return this->csr_bus.re;
}
long int Spirit::get_csr_bus_we()
{
    return this->csr_bus.we;
}
long int Spirit::get_csr_bus_write_type()
{
    return this->csr_bus.write_type;
}
long int Spirit::get_csr_bus_wstrb()
{
    return this->csr_bus.wstrb;
}
long int Spirit::get_csr_bus_addr()
{
    return this->csr_bus.addr;
}
long int Spirit::get_csr_bus_wdata1()
{
    return this->csr_bus.wdata1;
}
long int Spirit::get_csr_bus_wdata2()
{
    return this->csr_bus.wdata2;
}
long int Spirit::get_csr_bus_rdata()
{
    return this->csr_bus.rdata;
}
long int Spirit::get_csr_bus_vestart()
{
    return this->csr_bus.vestart;
}
void Spirit::set_csr_bus_re(long int data)
{
    this->csr_bus.re = data;
}
void Spirit::set_csr_bus_we(long int data)
{
    this->csr_bus.we = data;
}
void Spirit::set_csr_bus_write_type(long int data)
{
    this->csr_bus.write_type = data;
}
void Spirit::set_csr_bus_wstrb(long int data)
{
    this->csr_bus.wstrb = data;
}
void Spirit::set_csr_bus_addr(long int data)
{
    this->csr_bus.addr = data;
}
void Spirit::set_csr_bus_wdata1(long int data)
{
    this->csr_bus.wdata1 = data;
}
void Spirit::set_csr_bus_wdata2(long int data)
{
    this->csr_bus.wdata2 = data;
}
void Spirit::set_csr_bus_rdata(long int data)
{
    this->csr_bus.rdata = data;
}
void Spirit::set_csr_bus_vestart(long int data)
{
    this->csr_bus.vestart = data;
}

void Spirit::make_sure_address_legal()
{
    if (this->spirit_observe.mem_addr < this->GLOBAL_START_ADDR_INIT)
        this->spirit_observe.mem_addr   = this->spirit_observe.mem_addr + this->GLOBAL_START_ADDR_INIT;
}

long int Spirit::get_csr(long int addr)
{
    if (addr == 0)
    {
        return this->csr.minstret;
    } else if (addr == 1) {
        return this->csr.mcycle;
    } else {
        return 0;
    }
}

long int Spirit::get_cpuregs(long int index)
{
    return this->cpuregs[index];
}

void Spirit::set_instr(long int data_msb, long int data_lsb)
{
    this->instr_sram_msb    =   data_msb;
    this->instr_sram_lsb    =   data_lsb;
}
