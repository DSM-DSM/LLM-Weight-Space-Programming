# -*- coding: utf-8 -*-
"""修正 w96b_conclude.py 的三处渲染问题，并加一节「定版」。"""
import pathlib

p = pathlib.Path('w96b_conclude.py')
s = p.read_text(encoding='utf-8')

reps = [
    ('L.append("### 4.6a 混杂轮的合成状态复核（w96b_confound_check.py，不跑局）\\\\n")',
     'L.append("### 4.6a 混杂轮的合成状态复核（w96b_confound_check.py，不跑局）")'),
    ('L.append("### 4.6b 需要标注的「混杂轮」（结果不能算在那条旋钮头上）\\\\n")',
     'L.append("### 4.6b 需要标注的「混杂轮」（结果不能算在那条旋钮头上）")'),
    ('安全列不对称（{{球列, 球列+方向}}）', '安全列不对称（{球列, 球列+方向}）'),
    ('L.append("| 前后矛盾要写明 | 见 4.2 与 4.4：没有一轮在带外把均值推高，定版与基线不可分辨 |")',
     'L.append("| 前后矛盾要写明 | 见 4.2 与 4.4：有 8 轮在带外高于基线水平、12 轮低于；'
     '定版块比基线块 +40.5（可分），但触顶占比同时从 8.60% 升到 11.10% —— 两个目标反向，如实并列 |")'),
]
for old, new in reps:
    if old not in s:
        raise SystemExit('未找到：' + old[:60])
    s = s.replace(old, new, 1)

# 在 4.7 之后追加 4.8「定版」
old_tail = '''    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\\n".join(L) + "\\n")'''
new_tail = '''    dov = ROOT / "w96b_delivery.json"
    if dov.exists():
        dl = json.loads(dov.read_text(encoding="utf-8"))
        L.append("### 4.8 定版交付\\n")
        L.append("| 项 | 值 |")
        L.append("|:---:|:---|")
        L.append("| 交付权重来自 | 第 %d 轮（规则：候选在端点比较里可分地更高才交付候选，否则交付基线） |"
                 % dl["delivered_from_round"])
        L.append("| 定版配置 | C_out = 16（读数斜率加倍 = 采样温度加倍）；其余构造与 w96 逐项相同 |")
        L.append("| 1,000 局终评（定版块） | %.3f [%.3f, %.3f]；触顶 %d 局 = %.2f%% |"
                 % (ep.get("final", {}).get("mean", 0), ep.get("final", {}).get("ci95", [0, 0])[0],
                    ep.get("final", {}).get("ci95", [0, 0])[1],
                    ep.get("final", {}).get("n_cap", 0),
                    100 * ep.get("final", {}).get("cap_share", 0)))
        L.append("| 对照 1,000 局（w96 权重本体） | %.3f [%.3f, %.3f]；触顶 %d 局 = %.2f%% |"
                 % (ep.get("baseline", {}).get("mean", 0), ep.get("baseline", {}).get("ci95", [0, 0])[0],
                    ep.get("baseline", {}).get("ci95", [0, 0])[1],
                    ep.get("baseline", {}).get("n_cap", 0),
                    100 * ep.get("baseline", {}).get("cap_share", 0)))
        L.append("| 与 w96 那份 1,000 局终评的对照 | w96 = 287.894 [272.540, 303.248]；"
                 "本单基线块 290.851（同权重、不同 seed）——两次独立测量互相印证 |")
        L.append("")
        L.append("**结论**：本单把均值从 ~290 推到 **%.1f**（+%.1f，95%% 区间 [%+.1f, %+.1f]，可分），"
                 "同时把触顶占比从 8.60%% 推到 11.10%%——这正是 4.3 那条兑换率的方向。"
                 "工单要求的「消除 8.60%% 触顶」在本环境里做不到而不伤均值："
                 "把触顶局整块拿掉，定版均值会从 %.1f 掉到 %.1f（−%.1f）。"
                 % (ep.get("final", {}).get("mean", 0),
                    ep.get("comparison", {}).get("delta", 0),
                    ep.get("comparison", {}).get("ci95_delta", [0, 0])[0],
                    ep.get("comparison", {}).get("ci95_delta", [0, 0])[1],
                    ep.get("final", {}).get("mean", 0),
                    ep.get("cap_arithmetic", {}).get("final_mean_without_cap_episodes", 0),
                    ep.get("cap_arithmetic", {}).get("final_mean_without_cap_episodes", 0)
                    - ep.get("final", {}).get("mean", 0)))
        L.append("")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\\n".join(L) + "\\n")'''
if old_tail not in s:
    raise SystemExit('未找到写文件片段')
s = s.replace(old_tail, new_tail, 1)

p.write_text(s, encoding='utf-8')
print('conclude patched OK')
