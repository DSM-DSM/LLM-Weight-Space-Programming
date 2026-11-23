#!/bin/bash
# V1 远端重放入口：prepare、diagnose、finalize 可分别断点执行。
set -euo pipefail
ROOT=/data2/work/docshift/v1_video
PY=/data2/envs/llm-surgery/bin/python
STAGE=${1:-all}
cd "$ROOT"
export PYTHONPATH="$ROOT/code:/data2/work/final-project${PYTHONPATH:+:$PYTHONPATH}"
export INTERNAL_API_TUNNEL=127.0.0.1:18444
if [[ "$STAGE" == "prepare" || "$STAGE" == "all" ]]; then
  : > run_v1.log
fi
touch run_v1.log
exec > >(tee -a run_v1.log) 2>&1
case "$STAGE" in
  prepare)
    "$PY" -u code/v1_main.py prepare --root "$ROOT"
    ;;
  diagnose)
    "$PY" -u code/v1_main.py diagnose --root "$ROOT"
    ;;
  finalize)
    "$PY" -u code/v1_main.py finalize --root "$ROOT"
    "$PY" -u code/verify_v1.py --root "$ROOT"
    echo V1_OK
    ;;
  all)
    "$PY" -u code/v1_main.py prepare --root "$ROOT"
    "$PY" -u code/v1_main.py diagnose --root "$ROOT"
    "$PY" -u code/v1_main.py finalize --root "$ROOT"
    "$PY" -u code/verify_v1.py --root "$ROOT"
    echo V1_OK
    ;;
  *)
    echo "未知 stage: $STAGE" >&2
    exit 2
    ;;
esac
