#!/bin/bash
# S1 一键重放：new-5090；已有 checkpoint 自动复用，A5 逐单元受 headroom 门控制。
set -euo pipefail
cd /data2/work/docshift/s1
export S1_HOST=new5090
export S1_GPU=rtx5090
export S1_DATA=/data2/work/docshift/data
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)
echo "PRECHECK free_MiB=${free} compute_apps=${apps:-none}"
if [ "$free" -lt 12000 ] && [ -n "$apps" ]; then
  echo "RESOURCE_SKIP：按降级链应改投下一台；绝不挤占他人作业。"
  exit 2
fi
PY=/data2/envs/llm-surgery/bin/python
"$PY" -u code/s1_main.py --phase base --resume
"$PY" -u code/s1_main.py --phase llm --resume
"$PY" code/build_report.py
"$PY" code/validate_s1.py
"$PY" -u code/s1_main.py --phase finalize
"$PY" code/validate_s1.py --final
