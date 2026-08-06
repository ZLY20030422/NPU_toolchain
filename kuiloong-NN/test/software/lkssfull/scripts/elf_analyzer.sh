
run_model_compiler() {
    echo "--- 开始分析编译链接 ---"
    
    nm -n build/firmware.elf > build/elf_symbols.txt
    python scripts/elf_analyzer.py build/elf_symbols.txt --output=build/elf_analysis_report.txt > /dev/null 2>&1
    # python scripts/npu_bin_print.py build/firmware.bin --output=build/firmware_dump.txt
    echo "--- 处理完成 ---"
}

