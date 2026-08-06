
#ifndef __TIME_HPP__
#define __TIME_HPP__

// Provide a lightweight cycle-based timer; mark inline to avoid multiple definitions across TU.
static inline long time()
{
	int cycles;
	asm volatile ("rdcycle %0" : "=r"(cycles));
	return cycles;
}

static inline long insn()
{
	int insns;
	asm volatile ("rdinstret %0" : "=r"(insns));
	return insns;
}

static inline uint64_t time64()
{
    uint64_t cycles;
    asm volatile ("rdcycle %0" : "=r"(cycles) :: "memory");
    return cycles;
}


#endif
