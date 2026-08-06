#!/usr/bin/env bash

set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MLIR_DIR="${ROOT_DIR}/kuiloong-mlir"
NN_DIR="${ROOT_DIR}/kuiloong-NN/test/software/lkssfull"
SIM_LOG_DIR="${ROOT_DIR}/kuiloong-sim/log"

LOG_ROOT="${1:-${ROOT_DIR}/batch_logs/latest}"
if [[ "${LOG_ROOT}" != /* ]]; then
  LOG_ROOT="${ROOT_DIR}/${LOG_ROOT}"
fi
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"

CASES=(
  "kws_0509_16k"
  "vww_32_0511_32K"
  "resnet_32K_0513_nops"
  "ad01_96_0610_24K_I2"
  "best_r2_0527_24k"
  "mnist_0519_16K"
)

reset_dir() {
  local dir="$1"

  if [ -z "${dir}" ] || [ "${dir}" = "/" ]; then
    echo "[ERROR] invalid directory: ${dir}"
    exit 1
  fi

  case "${dir}" in
    "${ROOT_DIR}/batch_logs/"*|"${SIM_LOG_DIR}/"*)
      ;;
    *)
      echo "[ERROR] refusing to clear unexpected directory: ${dir}"
      exit 1
      ;;
  esac

  rm -rf "${dir}"
  mkdir -p "${dir}"
}

reset_dir "${LOG_ROOT}"
STATUS_FILE="${LOG_ROOT}/status.tsv"
printf "case\tstep\tstatus\tlog\n" > "${STATUS_FILE}"

run_step() {
  local case_name="$1"
  local step_name="$2"
  local work_dir="$3"
  local log_file="$4"
  shift 4
  local status_log_file="${STATUS_LOG_FILE:-${log_file}}"

  mkdir -p "$(dirname "${log_file}")"

  {
    echo "case: ${case_name}"
    echo "step: ${step_name}"
    echo "workdir: ${work_dir}"
    echo "command: $*"
    echo "started_at: $(date '+%F %T')"
    echo
  } > "${log_file}"

  echo "[RUN] ${case_name} / ${step_name}"
  (
    cd "${work_dir}" || exit 1
    "$@"
  ) >> "${log_file}" 2>&1

  local status=$?
  {
    echo
    echo "finished_at: $(date '+%F %T')"
    echo "exit_code: ${status}"
  } >> "${log_file}"

  if [ "${status}" -eq 0 ]; then
    printf "%s\t%s\tPASS\t%s\n" "${case_name}" "${step_name}" "${status_log_file}" >> "${STATUS_FILE}"
    echo "[PASS] ${case_name} / ${step_name}"
  else
    printf "%s\t%s\tFAIL(%s)\t%s\n" "${case_name}" "${step_name}" "${status}" "${status_log_file}" >> "${STATUS_FILE}"
    echo "[FAIL] ${case_name} / ${step_name}, log: ${log_file}"
  fi

  return "${status}"
}

copy_sim_logs() {
  local case_name="$1"
  local case_log_dir="$2"
  local src_dir="${SIM_LOG_DIR}/${case_name}"
  local src_log="${src_dir}/gcc_backend.log"
  local dst_log="${case_log_dir}/gcc_backend.log"
  local dst_dir="${case_log_dir}/sim_log"

  if [ ! -f "${src_log}" ]; then
    echo "[WARN] gcc_backend.log not found: ${src_log}"
    return 1
  fi

  cp "${src_log}" "${dst_log}"

  if [ -d "${src_dir}" ]; then
    rm -rf "${dst_dir}"
    cp -a "${src_dir}" "${dst_dir}"
  fi

  echo "[INFO] copied gcc_backend.log: ${src_log} -> ${dst_log}"
}

handle_failure() {
  local status="$1"
  local case_name="$2"
  local step_name="$3"

  if [ "${status}" -ne 0 ] && [ "${CONTINUE_ON_ERROR}" != "1" ]; then
    echo "[STOP] ${case_name} / ${step_name} failed. Set CONTINUE_ON_ERROR=1 to keep running."
    echo "[INFO] logs: ${LOG_ROOT}"
    exit "${status}"
  fi
}

echo "log root: ${LOG_ROOT}"
echo "continue on error: ${CONTINUE_ON_ERROR}"
echo

for case_name in "${CASES[@]}"; do
  case_log_dir="${LOG_ROOT}/${case_name}"
  mkdir -p "${case_log_dir}"

  model_path="model/${case_name}/"

  run_step "${case_name}" "01_compile_batch" "${MLIR_DIR}" "${case_log_dir}/01_compile_batch.log" \
    bash compile_batch.sh "${model_path}" "${case_name}" "${case_name}" fix
  status=$?
  handle_failure "${status}" "${case_name}" "01_compile_batch"
  [ "${status}" -ne 0 ] && continue

  run_step "${case_name}" "02_my_testcase" "${NN_DIR}" "${case_log_dir}/02_my_testcase.log" \
    bash my_testcase.sh lkssfull "${case_name}"
  status=$?
  handle_failure "${status}" "${case_name}" "02_my_testcase"
  [ "${status}" -ne 0 ] && continue

  reset_dir "${SIM_LOG_DIR}/${case_name}"

  STATUS_LOG_FILE="${case_log_dir}/gcc_backend.log" run_step "${case_name}" "03_run_pp" "${ROOT_DIR}" "${case_log_dir}/03_run_pp_stdout.log" \
    bash scripts/sim/run_pp.sh case "${case_name}"
  status=$?
  copy_sim_logs "${case_name}" "${case_log_dir}" | tee -a "${case_log_dir}/03_run_pp_stdout.log"
  handle_failure "${status}" "${case_name}" "03_run_pp"
done

echo
echo "[DONE] logs: ${LOG_ROOT}"
echo "[DONE] status: ${STATUS_FILE}"
