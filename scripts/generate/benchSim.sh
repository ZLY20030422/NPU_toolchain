#!/bin/bash

WORK_DIR=$(pwd)

cd "$WORK_DIR"

bash scripts/sim/run_pp.sh case 11_appbestr2

bash scripts/sim/run_pp.sh case 12_appmaterial

bash scripts/sim/run_pp.sh case 13_mlperfad01

bash scripts/sim/run_pp.sh case 14_mlperfvww

bash scripts/sim/run_pp.sh case 15_mlperfresnet

# bash scripts/sim/run_pp.sh case 16_mlperfkws

# bash scripts/sim/run_pp.sh case 17_mlperfstrww