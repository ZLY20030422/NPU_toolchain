cd /workdir/gitee_toolchain/kuiloong-mlir && bash compile_batch.sh model/resnet_32K_0513_nops/ resnet_32K_0513_nops resnet_32K_0513_nops fix

cd /workdir/gitee_toolchain/kuiloong-NN/test/software/lkssfull && bash my_testcase.sh lkssfull resnet_32K_0513_nops

cd /workdir/gitee_toolchain/kuiloong-sim && python3 main_config_pp.py --case resnet_32K_0513_nops --log warning --logpath log/resnet_32K_0513_nops/ --mode fix