cd /workdir/gitee_toolchain/kuiloong-mlir && bash compile_batch.sh model/ad01_0509_32k_new/ ad01_0509_32k_new ad01_0509_32k_new fix

cd /workdir/gitee_toolchain/kuiloong-NN/test/software/lkssfull && bash my_testcase.sh lkssfull ad01_0509_32k_new

cd /workdir/gitee_toolchain/kuiloong-sim && python3 main_config_pp.py --case ad01_0509_32k_new --log warning --logpath log/ad01_0509_32k_new/ --mode fix
