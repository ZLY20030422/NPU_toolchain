/**
 * NPU Dhrystone 2.1 Benchmark - RISC-V 跑分
 * DMIPS/MHz = 1000000 / (cycles_per_run) / 1757
 * 1757 为 Dhrystone 2.1 标准参考值
 */
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"

void *memcpy_rv(void *dst, const void *src, size_t n);

#define REG32(addr) (*(volatile uint32_t *)(addr))

/* Dhrystone 类型定义 */
#ifndef REG
#define REG
#endif
#ifndef _DHRY_TYPES_
#define _DHRY_TYPES_
#ifdef NOENUM
#define Ident_1 0
#define Ident_2 1
#define Ident_3 2
#define Ident_4 3
#define Ident_5 4
typedef int Enumeration;
#else
typedef enum { Ident_1, Ident_2, Ident_3, Ident_4, Ident_5 } Enumeration;
#endif
#define Null 0
#define true 1
#define false 0
typedef int One_Thirty;
typedef int One_Fifty;
typedef char Capital_Letter;
typedef int Boolean;
typedef char Str_30[31];
typedef int Arr_1_Dim[50];
typedef int Arr_2_Dim[50][50];

typedef struct record {
    struct record *Ptr_Comp;
    Enumeration Discr;
    union {
        struct {
            Enumeration Enum_Comp;
            int Int_Comp;
            char Str_Comp[31];
        } var_1;
        struct {
            Enumeration E_Comp_2;
            char Str_2_Comp[31];
        } var_2;
        struct {
            char Ch_1_Comp;
            char Ch_2_Comp;
        } var_3;
    } variant;
} Rec_Type, *Rec_Pointer;

#define structassign(d, s) (memcpy_rv(&(d), &(s), sizeof(Rec_Type)))
#endif /* _DHRY_TYPES_ */

/* 前向声明 */
void Proc_1(Rec_Pointer Ptr_Val_Par);
void Proc_2(One_Fifty *Int_Par_Ref);
void Proc_3(Rec_Pointer *Ptr_Ref_Par);
void Proc_4(void);
void Proc_5(void);
void Proc_6(Enumeration Enum_Val_Par, Enumeration *Enum_Ref_Par);
void Proc_7(One_Fifty Int_1_Par_Val, One_Fifty Int_2_Par_Val, One_Fifty *Int_Par_Ref);
void Proc_8(Arr_1_Dim Arr_1_Par_Ref, Arr_2_Dim Arr_2_Par_Ref, int Int_1_Par_Val, int Int_2_Par_Val);
Enumeration Func_1(Capital_Letter Ch_1_Par_Val, Capital_Letter Ch_2_Par_Val);
Boolean Func_2(Str_30 Str_1_Par_Ref, Str_30 Str_2_Par_Ref);
Boolean Func_3(Enumeration Enum_Par_Val);

/* 全局变量 */
volatile Rec_Pointer Ptr_Glob, Next_Ptr_Glob;
volatile int Int_Glob;
volatile Boolean Bool_Glob;
volatile char Ch_1_Glob, Ch_2_Glob;
volatile int Arr_1_Glob[50];
volatile int Arr_2_Glob[50][50];

/* RISC-V cycle 计数 */
static inline uint32_t rdcycle(void) {
    uint32_t cycle;
    __asm__ volatile("rdcycle %0" : "=r"(cycle));
    return cycle;
}

/* Proc_6 */
void Proc_6(Enumeration Enum_Val_Par, Enumeration *Enum_Ref_Par) {
    *Enum_Ref_Par = Enum_Val_Par;
    if (!Func_3(Enum_Val_Par))
        *Enum_Ref_Par = Ident_4;
    switch (Enum_Val_Par) {
        case Ident_1: *Enum_Ref_Par = Ident_1; break;
        case Ident_2: *Enum_Ref_Par = (Int_Glob > 100) ? Ident_1 : Ident_4; break;
        case Ident_3: *Enum_Ref_Par = Ident_2; break;
        case Ident_4: break;
        case Ident_5: *Enum_Ref_Par = Ident_3; break;
    }
}

/* Proc_7 */
void Proc_7(One_Fifty Int_1_Par_Val, One_Fifty Int_2_Par_Val, One_Fifty *Int_Par_Ref) {
    One_Fifty Int_Loc = Int_1_Par_Val + 2;
    *Int_Par_Ref = Int_2_Par_Val + Int_Loc;
}

/* Proc_8 */
void Proc_8(Arr_1_Dim Arr_1_Par_Ref, Arr_2_Dim Arr_2_Par_Ref, int Int_1_Par_Val, int Int_2_Par_Val) {
    int Int_Loc = Int_1_Par_Val + 5;
    Arr_1_Par_Ref[Int_Loc] = Int_2_Par_Val;
    Arr_1_Par_Ref[Int_Loc + 1] = Arr_1_Par_Ref[Int_Loc];
    Arr_1_Par_Ref[Int_Loc + 30] = Int_Loc;
    for (int Int_Index = Int_Loc; Int_Index <= Int_Loc + 1; ++Int_Index)
        Arr_2_Par_Ref[Int_Loc][Int_Index] = Int_Loc;
    Arr_2_Par_Ref[Int_Loc][Int_Loc - 1] += 1;
    Arr_2_Par_Ref[Int_Loc + 20][Int_Loc] = Arr_1_Par_Ref[Int_Loc];
    Int_Glob = 5;
}

/* Func_1 */
Enumeration Func_1(Capital_Letter Ch_1_Par_Val, Capital_Letter Ch_2_Par_Val) {
    Capital_Letter Ch_1_Loc = Ch_1_Par_Val;
    Capital_Letter Ch_2_Loc = Ch_1_Loc;
    if (Ch_2_Loc != Ch_2_Par_Val)
        return Ident_1;
    Ch_1_Glob = Ch_1_Loc;
    return Ident_2;
}

/* Func_2 */
Boolean Func_2(Str_30 Str_1_Par_Ref, Str_30 Str_2_Par_Ref) {
    One_Thirty Int_Loc = 2;
    Capital_Letter Ch_Loc = 'A';
    while (Int_Loc <= 2) {
        if (Func_1(Str_1_Par_Ref[Int_Loc], Str_2_Par_Ref[Int_Loc + 1]) == Ident_1) {
            Ch_Loc = 'A';
            Int_Loc += 1;
        }
    }
    if (Ch_Loc >= 'W' && Ch_Loc < 'Z') Int_Loc = 7;
    if (Ch_Loc == 'R') return true;
    return (strcmp(Str_1_Par_Ref, Str_2_Par_Ref) <= 0) ? false : true;
}

/* Func_3 */
Boolean Func_3(Enumeration Enum_Par_Val) {
    return (Enum_Par_Val == Ident_3) ? true : false;
}

/* Proc_1 */
void Proc_1(Rec_Pointer Ptr_Val_Par) {
    Rec_Pointer Next_Record = Ptr_Val_Par->Ptr_Comp;
    structassign(*Ptr_Val_Par->Ptr_Comp, *Ptr_Glob);
    Ptr_Val_Par->variant.var_1.Int_Comp = 5;
    Next_Record->variant.var_1.Int_Comp = Ptr_Val_Par->variant.var_1.Int_Comp;
    Next_Record->Ptr_Comp = Ptr_Val_Par->Ptr_Comp;
    Proc_3(&Next_Record->Ptr_Comp);
    if (Next_Record->Discr == Ident_1) {
        Next_Record->variant.var_1.Int_Comp = 6;
        Proc_6(Ptr_Val_Par->variant.var_1.Enum_Comp, &Next_Record->variant.var_1.Enum_Comp);
        Next_Record->Ptr_Comp = Ptr_Glob->Ptr_Comp;
        Proc_7(Next_Record->variant.var_1.Int_Comp, 10, &Next_Record->variant.var_1.Int_Comp);
    } else {
        structassign(*Ptr_Val_Par, *Ptr_Val_Par->Ptr_Comp);
    }
}

/* Proc_2 */
void Proc_2(One_Fifty *Int_Par_Ref) {
    One_Fifty Int_Loc = *Int_Par_Ref + 10;
    Enumeration Enum_Loc = Ident_2;  /* 保证至少执行一次 */
    do {
        if (Ch_1_Glob == 'A') {
            Int_Loc -= 1;
            *Int_Par_Ref = Int_Loc - Int_Glob;
            Enum_Loc = Ident_1;
        }
    } while (Enum_Loc != Ident_1);
}

/* Proc_3 */
void Proc_3(Rec_Pointer *Ptr_Ref_Par) {
    if (Ptr_Glob != Null)
        *Ptr_Ref_Par = Ptr_Glob->Ptr_Comp;
    Proc_7(10, Int_Glob, &Ptr_Glob->variant.var_1.Int_Comp);
}

/* Proc_4 */
void Proc_4(void) {
    Bool_Glob = (Ch_1_Glob == 'A') | Bool_Glob;
    Ch_2_Glob = 'B';
}

/* Proc_5 */
void Proc_5(void) {
    Ch_1_Glob = 'A';
    Bool_Glob = false;
}

/* Dhrystone 2.1 标准参考值，用于计算 DMIPS */
#define DHRYSTONE_REF 1757

int main(void) {
    malloc_initial();
    volatile One_Fifty Int_1_Loc, Int_2_Loc, Int_3_Loc;
    volatile char Ch_Index;
    volatile Enumeration Enum_Loc;
    volatile Str_30 Str_1_Loc, Str_2_Loc;
    volatile int Run_Index;
    int Number_Of_Runs = 100;  /* 跑分迭代次数，可调整 */

    uint32_t Begin_Cycle, End_Cycle, User_Cycle;
    int Dmips_x10000;  /* DMIPS/MHz * 10000，避免浮点 */

    /* 初始化 */
    Next_Ptr_Glob = (Rec_Pointer)malloc(sizeof(Rec_Type));
    Ptr_Glob = (Rec_Pointer)malloc(sizeof(Rec_Type));
    Ptr_Glob->Ptr_Comp = Next_Ptr_Glob;
    Ptr_Glob->Discr = Ident_1;
    Ptr_Glob->variant.var_1.Enum_Comp = Ident_3;
    Ptr_Glob->variant.var_1.Int_Comp = 40;
    strcpy(Ptr_Glob->variant.var_1.Str_Comp, "DHRYSTONE PROGRAM, SOME STRING");
    strcpy((char *)Str_1_Loc, "DHRYSTONE PROGRAM, 1'ST STRING");
    Arr_2_Glob[8][7] = 10;

    printf_("Dhrystone 2.1 Benchmark (RV)\n");
    printf_("Runs: %d\n", Number_Of_Runs);

    /* 开始计时 */
    Begin_Cycle = rdcycle();

    for (Run_Index = 1; Run_Index <= Number_Of_Runs; ++Run_Index) {
        Proc_5();
        Proc_4();
        Int_1_Loc = 2;
        Int_2_Loc = 3;
        strcpy((char *)Str_2_Loc, "DHRYSTONE PROGRAM, 2'ND STRING");
        Enum_Loc = Ident_2;
        Bool_Glob = !Func_2((char *)Str_1_Loc, (char *)Str_2_Loc);

        while (Int_1_Loc < Int_2_Loc) {
            Int_3_Loc = 5 * Int_1_Loc - Int_2_Loc;
            Proc_7(Int_1_Loc, Int_2_Loc, (One_Fifty *)&Int_3_Loc);
            Int_1_Loc += 1;
        }
        Proc_8((int *)Arr_1_Glob, (int(*)[50])Arr_2_Glob, Int_1_Loc, Int_3_Loc);
        Proc_1(Ptr_Glob);

        for (Ch_Index = 'A'; Ch_Index <= Ch_2_Glob; ++Ch_Index) {
            if (Enum_Loc == Func_1(Ch_Index, 'C')) {
                Proc_6(Ident_1, (Enumeration *)&Enum_Loc);
                strcpy((char *)Str_2_Loc, "DHRYSTONE PROGRAM, 3'RD STRING");
                Int_2_Loc = Run_Index;
                Int_Glob = Run_Index;
            }
        }
        Int_2_Loc = Int_2_Loc * Int_1_Loc;
        Int_1_Loc = Int_2_Loc / Int_3_Loc;
        Int_2_Loc = 7 * (Int_2_Loc - Int_3_Loc) - Int_1_Loc;
        Proc_2((One_Fifty *)&Int_1_Loc);
    }

    /* 结束计时 */
    End_Cycle = rdcycle();
    User_Cycle = End_Cycle - Begin_Cycle;

    /* 计算 DMIPS/MHz: 1000000 / (User_Cycle/Number_Of_Runs) / 1757 */
    Dmips_x10000 = (int)((1000000UL * Number_Of_Runs * 10000UL) / (User_Cycle * DHRYSTONE_REF));

    printf_("Total cycles: %u\n", (unsigned)User_Cycle);
    printf_("Cycles/run: %u\n", (unsigned)(User_Cycle / Number_Of_Runs));
    printf_("DMIPS/MHz: %d/10000\n", Dmips_x10000);

    /* 校验结果 */
    if (Int_Glob == 5 && Bool_Glob == 1 && Ch_1_Glob == 'A' && Ch_2_Glob == 'B') {
        printf_("PASS: Dhrystone result verified\n");
    } else {
        printf_("FAIL: Int_Glob=%d Bool=%d Ch1=%c Ch2=%c\n",
                Int_Glob, Bool_Glob, Ch_1_Glob, Ch_2_Glob);
    }

    /* 测试完成标志 - 与其他 npu case 一致 */
    set_npu_done();
}