import json, numpy as np
from pathlib import Path
for k in (0, 20, 31, 36, 37, 39):
    p = Path("w64b_round_data/w64b_round%d_forward.json" % k)
    if not p.exists(): continue
    f = json.loads(p.read_text(encoding="utf-8"))
    s = np.asarray(f["per_episode_scores"], float)
    q = np.percentile(s, [10,25,50,75,90,99])
    print("R%-2d mean=%7.3f sd=%6.2f med=%5.1f p10=%5.1f p25=%5.1f p75=%5.1f p90=%6.1f p99=%6.1f max=%5.0f  n>=100:%3d n>=200:%3d steps_med=%4d"
          % (k, s.mean(), s.std(ddof=1), q[2], q[0], q[1], q[3], q[4], q[5], s.max(), int((s>=100).sum()), int((s>=200).sum()), f["steps_median"]))
    # 去掉最大的 5 局后的均值（稳健性）
    srt = np.sort(s)
    print("     去掉最大 5 局后均值 = %.3f（原 %.3f）；最小 5 局 = %s" % (srt[:-5].mean(), s.mean(), srt[:5]))
