#!/bin/bash

WORK_DIR=$(pwd)

cd "$WORK_DIR"


bash scripts/sim/run_pp.sh case mlperf_material

bash scripts/sim/run_pp.sh case mlperf_material

bash scripts/sim/run_pp.sh case mlperf_ad01

bash scripts/sim/run_pp.sh case mlperf_resnet

bash scripts/sim/run_pp.sh case mlperf_kws

bash scripts/sim/run_pp.sh case mlperf_strww