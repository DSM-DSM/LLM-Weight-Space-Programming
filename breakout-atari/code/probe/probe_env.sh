# Atari/ALE 环境探测脚本（只读，不安装、不下载）
# 用法：bash probe_env.sh <python1> <python2> ...
set +e

run_one() {
  PY="$1"
  echo "----- PYINTERP $PY"
  if ! command -v "$PY" >/dev/null 2>&1 && [ ! -x "$PY" ]; then
    echo "PY_NOT_FOUND"
    return 0
  fi
  "$PY" - <<'PYEOF'
import importlib, sys
def v(m):
    try:
        mod = importlib.import_module(m)
        return getattr(mod, '__version__', 'unknown')
    except Exception as e:
        return 'ERR:' + str(e).replace('\n', ' | ')[:140]
print('python_version ::', sys.version.split()[0], '::', sys.executable)
for m in ['ale_py', 'gymnasium', 'gym', 'atari_py', 'minatar', 'numpy']:
    print(m, '::', v(m))
PYEOF
  "$PY" - <<'PYEOF'
try:
    import gymnasium as gym
    import ale_py
    gym.register_envs(ale_py)
    e = gym.make('ALE/Breakout-v5')
    print('env_create_ok :: True')
    print('obs_space ::', e.observation_space)
    print('action_space ::', e.action_space)
    e.close()
except Exception as ex:
    print('env_create_ok :: False')
    print('env_error ::', str(ex).replace('\n', ' | ')[:220])
PYEOF
}

for P in "$@"; do
  run_one "$P"
done

echo "----- DISK"
df -h / /data /data2 /root /tmp 2>/dev/null | awk 'NR==1 || !seen[$0]++'
echo "----- GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>&1 | head -8
else
  echo "nvidia-smi_not_found"
fi
echo "----- DONE"
