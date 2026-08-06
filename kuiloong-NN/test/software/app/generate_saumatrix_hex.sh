for i in $(seq 0 199)
do
    sh my_testcase.sh int8_sau_normconv$i  INT8_SAU_NORMCONV_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int16_sau_normconv$i  INT16_SAU_NORMCONV_TEST_ID=$i VTYPE_INT16
done

for i in $(seq 0 240)
do
    sh my_testcase.sh int8_sau_matmul$i  INT8_SAU_MATMUL_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_sau_fc$i  INT8_SAU_FC_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int16_sau_matmul$i  INT16_SAU_MATMUL_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_sau_fc$i  INT16_SAU_FC_TEST_ID=$i VTYPE_INT16
done

for i in $(seq 241 333)
do
    sh my_testcase.sh int8_sau_matmul$i  INT8_SAU_MATMUL_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_sau_fc$i  INT8_SAU_FC_TEST_ID=$i VTYPE_INT8
done

sshpass -p "acelab123" scp -r /home/zbn/Simulator/hhq/kuiloong-toolchain/kuiloong-NN/test/testcase/int*_sau_* huhaiqin@10.0.0.46:/home/huhaiqin/npu_verif/npu_lpnpu/npu_lpnpu/testcase/mikui/
# sshpass -p "acelab123" scp -r /home/zbn/Simulator/hhq/kuiloong-toolchain/kuiloong-NN/test/testcase/int16_sau_normconv* huhaiqin@10.0.0.46:/home/huhaiqin/npu_verif/npu_lpnpu/npu_lpnpu/testcase/mikui/
