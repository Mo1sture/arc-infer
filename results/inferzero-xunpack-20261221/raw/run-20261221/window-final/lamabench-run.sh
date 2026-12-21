#!/bin/bash
set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
set -u
exec "$@"
