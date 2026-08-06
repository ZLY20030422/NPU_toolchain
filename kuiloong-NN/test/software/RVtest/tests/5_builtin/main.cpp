// component
#include "stdint.h"
#include "string.h"
#include "stdlib/time.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

/**
 * @Tim 测试异构计算单元的builtin指令下发和读取
 * 包括CSR操作、向量运算和矩阵指令测试
 */
void test_builtin_norun()
{
	ACENN_DEBUG("=== Builtin Instruction Test Start ===");
	
	// ========== 1. 向量单元配置测试 ==========
	ACENN_DEBUG("\n[1] Vector Unit Configuration Test:");
	
	// 配置VEU参数
	uint32_t veu_cfg = RESET(0) | SHIFT(4) | MODE(CFG_I8) | 
	                   CLEAR_OB(1) | WRITE_BACK(1) | SCALAR_EN(0);
	__kuiloong_ace_vsetcsr(veu_cfg, VEUCFG);
	uint32_t readback_cfg = __kuiloong_ace_vgetcsr(VEUCFG);
	printf_("  VEUCFG set=0x%x, read=0x%x\n", veu_cfg, readback_cfg);
	
	// 设置向量长度
	__kuiloong_ace_vsetcsr(128, VEUVLEN);  // 128 bits = 16 bytes
	uint32_t vlen = __kuiloong_ace_vgetcsr(VEUVLEN);
	printf_("  VEUVLEN = %d bits\n", vlen);
	
	// 设置掩码
	__kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
	printf_("  VEUMASK = 0x%x\n", __kuiloong_ace_vgetcsr(VEUMASK));
	
	// 准备测试数据缓冲区
	const static int8_t test_data1[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
	const static int8_t test_data2[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
	int8_t output_data[16];
	
	uint32_t raddr1 = (uint32_t)(uintptr_t)test_data1;
	uint32_t raddr2 = (uint32_t)(uintptr_t)test_data2;
	uint32_t waddr = (uint32_t)(uintptr_t)output_data;
	
	// 设置写地址
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	printf_("  VEUWADDR = 0x%x\n", __kuiloong_ace_vgetcsr(VEUWADDR));
	
	printf_("  Read Addr1 = 0x%x\n", raddr1);
	printf_("  Read Addr2 = 0x%x\n", raddr2);
	
	// ========== 2. CSR位操作测试 ==========
	ACENN_DEBUG("\n[2] CSR Bit Operation Test:");
	
	// OR操作测试
	__kuiloong_ace_vsetcsr(0x00, VEUMASK);
	__kuiloong_ace_vorcsr(0x0F, VEUMASK);
	printf_("  VEUMASK after OR 0x0F: 0x%x\n", __kuiloong_ace_vgetcsr(VEUMASK));
	
	// AND操作测试
	__kuiloong_ace_vandcsr(0xF0, VEUMASK);
	printf_("  VEUMASK after AND 0xF0: 0x%x\n", __kuiloong_ace_vgetcsr(VEUMASK));
	
	// 恢复掩码
	__kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
	
	// ========== 3. 向量运算指令测试 (使用地址作为操作数) ==========
	ACENN_DEBUG("\n[3] Vector Instruction Test (with memory addresses):");
	
	// 等待VEU空闲
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// 向量加法 - 地址作为指令操作数传递，不通过VEURADDR1/2设置
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vadd(raddr1, raddr2);
	printf_("  VADD executed: input1=0x%x, input2=0x%x, output=0x%x\n", raddr1, raddr2, waddr);
	
	// 等待完成
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	printf_("  Output data: [%d, %d, %d, %d...]\n", 
	        output_data[0], output_data[1], output_data[2], output_data[3]);
	
	// 向量减法
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vsub(raddr1, raddr2);
	printf_("  VSUB executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// 向量最小值
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vmin(raddr1, raddr2);
	printf_("  VMIN executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// 向量最大值
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vmax(raddr1, raddr2);
	printf_("  VMAX executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// ========== 4. 向量逻辑运算 ==========
	ACENN_DEBUG("\n[4] Vector Logic Operations:");
	
	// 向量与操作
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vand(raddr1, raddr2);
	printf_("  VAND executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// 向量或操作
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vor(raddr1, raddr2);
	printf_("  VOR executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// 向量异或操作
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vxor(raddr1, raddr2);
	printf_("  VXOR executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// ========== 5. 向量移位和移动 ==========
	ACENN_DEBUG("\n[5] Vector Shift and Move:");
	
	// 向量逻辑右移
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vssrl(raddr1, 2);
	printf_("  VSSRL(addr, 2) executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// 向量算术右移
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vssra(raddr1, 2);
	printf_("  VSSRA(addr, 2) executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// 向量移动
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	__kuiloong_ace_vmv(raddr1);
	printf_("  VMV executed\n");
	while(__kuiloong_ace_vgetcsr(VEUSTATUS) & 0x1) {};
	
	// ========== 6. 矩阵SAU指令测试 ==========
	ACENN_DEBUG("\n[6] Matrix SAU Instruction Test:");
	
	// 测试SAU指令1
	uint32_t ins1_lsb = 0x00000000;  // register_mode | conv_kernel | stride_mode | shift_mode
	uint32_t ins1_msb = 0x00000000;  // transpose_mode | cutbit
	__kuiloong_ace_msetins1(ins1_lsb, ins1_msb);
	uint32_t read_ins1_lsb = __kuiloong_ace_mgetins1lsb();
	uint32_t read_ins1_msb = __kuiloong_ace_mgetins1msb();
	printf_("  INS1: Set[0x%x, 0x%x], Get[0x%x, 0x%x]\n", 
	        ins1_lsb, ins1_msb, read_ins1_lsb, read_ins1_msb);
	
	// 测试SAU指令2 - 维度信息
	uint32_t ins2_lsb = 0x00010101;  // k_x | a_x | d_x
	uint32_t ins2_msb = 0x00090808;  // k_ch | a_ch | d_ch
	__kuiloong_ace_msetins2(ins2_lsb, ins2_msb);
	uint32_t read_ins2_lsb = __kuiloong_ace_mgetins2lsb();
	uint32_t read_ins2_msb = __kuiloong_ace_mgetins2msb();
	printf_("  INS2: Set[0x%x, 0x%x], Get[0x%x, 0x%x]\n", 
	        ins2_lsb, ins2_msb, read_ins2_lsb, read_ins2_msb);
	
	// 测试SAU指令3 - 地址信息
	uint32_t ins3_lsb = 0x00001000;  // kernel address
	uint32_t ins3_msb = 0x00002000;  // input address
	__kuiloong_ace_msetins3(ins3_lsb, ins3_msb);
	uint32_t read_ins3_lsb = __kuiloong_ace_mgetins3lsb();
	uint32_t read_ins3_msb = __kuiloong_ace_mgetins3msb();
	printf_("  INS3: Set[0x%x, 0x%x], Get[0x%x, 0x%x]\n", 
	        ins3_lsb, ins3_msb, read_ins3_lsb, read_ins3_msb);
	
	// 测试SAU指令4 - 控制和输出地址
	uint32_t ins4_lsb = 0x00000001;  // enable | id | output_addr
	uint32_t ins4_msb = 0x02100000;  // bias_addr | work_mode | flow_mode | flow_times
	__kuiloong_ace_msetins4(ins4_lsb, ins4_msb);
	uint32_t read_ins4_lsb = __kuiloong_ace_mgetins4lsb();
	uint32_t read_ins4_msb = __kuiloong_ace_mgetins4msb();
	printf_("  INS4: Set[0x%x, 0x%x], Get[0x%x, 0x%x]\n", 
	        ins4_lsb, ins4_msb, read_ins4_lsb, read_ins4_msb);
	
	// ========== 7. 归约运算测试 ==========
	ACENN_DEBUG("\n[7] Reduction Operation Test:");
	
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	uint32_t vredsum_result = __kuiloong_ace_vredsum(raddr1);
	printf_("  VREDSUM result = 0x%x\n", vredsum_result);
	
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	uint32_t vredmin_result = __kuiloong_ace_vredmin(raddr1);
	printf_("  VREDMIN result = 0x%x\n", vredmin_result);
	
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	uint32_t vredmax_result = __kuiloong_ace_vredmax(raddr1);
	printf_("  VREDMAX result = 0x%x\n", vredmax_result);
	
	// ========== 8. 状态检查 ==========
	ACENN_DEBUG("\n[8] VEU Status Check:");
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	uint32_t veu_status = __kuiloong_ace_vgetcsr(VEUSTATUS);
	printf_("  VEUSTATUS = 0x%x (bit0: busy=%d)\n", veu_status, veu_status & 0x1);
	
	__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
	uint32_t veu_debug = __kuiloong_ace_vgetcsr(VEUDEBUG);
	printf_("  VEUDEBUG = 0x%x\n", veu_debug);
	
	ACENN_DEBUG("\n=== Builtin Instruction Test Complete ===");
}

void main()
{
	// malloc初始化
	malloc_initial();
	ACENN_DEBUG("-------- test benchmark start! --------");

	// 软件builtin测试
	test_builtin_norun();

	ACENN_DEBUG("-------- test benchmark over! --------");

	// 完成NPU的状态转换
    finish_npu();
}

