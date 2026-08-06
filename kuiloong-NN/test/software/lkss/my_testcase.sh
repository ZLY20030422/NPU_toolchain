#!/bin/bash

case_name="$1"
echo "你输入的测试用例名称是: $case_name"



echo "------------ 1\ compiling -------------"
cp nn/slice*.o nn2/
python scripts/change_object_prefix.py nn2/

# make sim > /dev/null
# make mod4 > /dev/null
make sim
make mod4
echo "模拟测试已完成"



echo "------------ 2\ post-processing -------------"
python3 scripts/split_firmware_bin.py 
python3 scripts/npu_bin_print.py build/npu_firmware.bin --output=build/npu_firmware_dump.txt



echo "------------ 3\ copying -------------"
target_dir="../../testcase/$case_name"
mkdir -p "$target_dir"
cp build/*.hex "$target_dir/"
cp build/*.txt "$target_dir/"
echo "文件已复制到目标文件夹"



# echo "------------ 4\ ftp 2 lingo -------------"
# FTP_HOST="192.168.76.170"
# FTP_USER="zhaobn"
# FTP_PASS="_A>#k%{E"
# FTP_DIR="~/npu_software"
# LOCAL_FILE="npu_firmware.bin"
# # 执行 FTP 上传
# cd build
# ftp -n $FTP_HOST <<EOF
# user $FTP_USER $FTP_PASS
# binary
# cd $FTP_DIR
# put $LOCAL_FILE
# bye
# EOF