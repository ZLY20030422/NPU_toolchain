cd /workdir/gitee_toolchain/kuiloong-mlir && bash compile_batch.sh model/vww_32_0511_32K/ vww_32_0511_32K vww_32_0511_32K fix

cd /workdir/gitee_toolchain/kuiloong-NN/test/software/lkssfull && bash my_testcase.sh lkssfull vww_32_0511_32K

cd /workdir/gitee_toolchain/kuiloong-sim && python3 main_config_pp.py --case vww_32_0511_32K --log warning --logpath log/vww_32_0511_32K/ --mode fix