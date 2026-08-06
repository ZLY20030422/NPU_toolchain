#!/bin/bash

MODE=${1:-ALL}

if [[ "$MODE" != "ALL" && "$MODE" != "MLIR" && "$MODE" != "NN" ]]; then
    echo "Usage: $0 [ALL|MLIR|NN]"
    exit 1
fi

MLIR_DIR=$(cd "$(dirname "$0")/../../kuiloong-mlir" && pwd)
LKSSFULL_DIR=$(cd "$(dirname "$0")/../../kuiloong-NN/test/software/lkssfull" && pwd)

FAILED=()

if [[ -t 1 ]]; then
    RED='\033[0;31m'
    BOLD='\033[1m'
    NC='\033[0m'
else
    RED=''
    BOLD=''
    NC=''
fi

run_mlir() {
    bash compile_batch.sh "$@" || FAILED+=("MLIR: $*")
}

run_nn() {
    bash my_testcase.sh "$@" || FAILED+=("NN: $*")
}

if [[ "$MODE" == "ALL" || "$MODE" == "MLIR" ]]; then
    cd "$MLIR_DIR"

    run_mlir model/app_bestr2_32KB_GRUfixed/ app_bestr2 11_appbestr2
    run_mlir model/app_best_DWPW_slice_output_32KB/ app_bestr2DW 11_appbestr2DW
    run_mlir model/app_material_slice_output_32KB/ app_material 12_appmaterial
    run_mlir model/mlperf_ad01_slice_output_32KB/ mlperf_ad01 13_mlperfad01
    run_mlir model/mlperf_ad01_slice_output_32KB_14/ mlperf_ad01_14 13_mlperfad01_14
    run_mlir model/mlperf_vww_slice_output_32KB/ mlperf_vww 14_mlperfvww
    run_mlir model/mlperf_resnet_slice_output_32KB/ mlperf_resnet 15_mlperfresnet
    run_mlir model/mlperf_kws_slice_output_64KB/ mlperf_kws_64 16_mlperfkws_64
    run_mlir model/mlperf_str_trans_slice_output_32KB/ mlperf_str 17_mlperfstrww
fi

if [[ "$MODE" == "ALL" || "$MODE" == "NN" ]]; then
    cd "$LKSSFULL_DIR"

    run_nn lkssfull_nn 11_appbestr2
    run_nn lkssfull_nn 11_appbestr2DW
    run_nn lkssfull_nn 12_appmaterial
    run_nn lkssfull_nn 13_mlperfad01
    run_nn lkssfull_nn 13_mlperfad01_14
    run_nn lkssfull_nn 14_mlperfvww
    run_nn lkssfull_nn 15_mlperfresnet
    run_nn lkssfull_nn 16_mlperfkws_64
    run_nn lkssfull_nn 17_mlperfstrww
fi

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo ""
    echo -e "${RED}${BOLD}===== FAILED TASKS =====${NC}"
    for item in "${FAILED[@]}"; do
        echo -e "  ${RED}[FAIL]${NC} $item"
    done
    echo -e "${RED}${BOLD}========================${NC}"
    exit 1
else
    echo ""
    echo "All tasks completed successfully."
fi