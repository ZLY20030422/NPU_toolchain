#!/usr/bin/env bash

set -euo pipefail

CONTAINER="${TOOLCHAIN_CONTAINER:-toolchain_container}"
WORKDIR="${TOOLCHAIN_WORKDIR:-/workdir/gitee_toolchain}"

usage() {
  cat <<'USAGE'
Usage:
  scripts/docker_toolchain.sh [options] [command...]
  scripts/docker_toolchain.sh /workdir/gitee_toolchain [command...]

Options:
  -c, --container NAME   Docker container name. Default: toolchain_container
  -w, --workdir PATH     Container workdir. Default: /workdir/gitee_toolchain
  -h, --help             Show this help.

Examples:
  scripts/docker_toolchain.sh ./run_all_commands.sh
  scripts/docker_toolchain.sh -w /workdir/gitee_toolchain/kuiloong-mlir \
    bash compile_batch.sh model/ad01_0509_32k_new/ ad01_0509_32k_new ad01_0509_32k_new fix
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    -c|--container)
      if [ "$#" -lt 2 ]; then
        echo "[ERROR] missing value for $1" >&2
        exit 2
      fi
      CONTAINER="$2"
      shift 2
      ;;
    -w|--workdir)
      if [ "$#" -lt 2 ]; then
        echo "[ERROR] missing value for $1" >&2
        exit 2
      fi
      WORKDIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [ "$#" -ge 2 ] && [[ "$1" == /workdir/* ]]; then
  WORKDIR="$1"
  shift
fi

if [ "$#" -eq 0 ]; then
  set -- /bin/bash
fi

docker exec -i -w "$WORKDIR" "$CONTAINER" /bin/bash -lc \
  'source /tools/env.sh >/dev/null 2>&1 && exec "$@"' bash "$@"
