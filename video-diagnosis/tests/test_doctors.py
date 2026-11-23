"""医生模块测试：随机医生与规则医生的处方必须通过 Schema 校验且结构合法。

这两个模块是实验里的对照组（B2 规则医生 / B3 随机医生）
----------------------------------------------------
它们存在的意义只有一个：证明"闭环的收益不是随便动动权重就能拿到"。
所以本文件关心的不是"医生开的处方对不对"（那是实验结果的事），而是两条更前置的性质：

    1. **合法**：产出必须能通过 Schema。对照臂不许因为"写错参数被拒绝"
       而少跑几轮 —— 那会让它在比较中天然吃亏，结论也就不可信了；
    2. **结构可预期**：随机臂的操作数受 max_ops 约束、规则臂的优先级与阈值
       必须严格按设计走。结构一变，"对照"就不再是设计里那个对照。

刻意不测 DeepSeek 医生：它依赖外部 API 与网络，塞进单元测试会让
`python -m unittest` 变成一个需要联网、会随机失败的慢测试。
"""

import unittest

import numpy as np

from neurosurg.doctor import random_doctor, rule_doctor
from neurosurg.schema import validate_prescription


class TestDoctors(unittest.TestCase):
    """随机医生（B3）测"怎么采都合法"，规则医生（B2）测"每一条规则都按设计生效"。"""

    def setUp(self):
        """准备一份最小诊断报告与常用参数（各用例共享，避免互相影响）。"""
        # 固定种子：随机医生吃的是 numpy Generator。种子不定，
        # 就复现不了某条"恰好落在区间端点"的处方 —— 而那正是最该被盯住的样本。
        self.rng = np.random.default_rng(0)
        # pattern 池与 MiniSimVP 的真实块名一一对应：`enc9*` 这类不存在的块
        # 会让处方全部变成"匹配不到 → skipped"的空转，随机臂等于白跑。
        self.patterns = ["stem*", "enc1*", "enc2*", "mid*", "dec1*", "dec2*", "head*"]

    def test_random_prescription_valid(self):
        """连抽 5 个 round，每条处方都要过 Schema，且操作数落在 1~3。

        WHY 循环扫 5 个 round 而不是只测一条：随机采样器的风险是**边界概率事件** ——
        sparsity 恰好采到上确界 0.9、lr 落在 1e-4 或 1e-2 端点。
        单条处方很容易漏过去，而随机臂在实验里要跑几十轮，
        每被 Schema 拒绝一次就少一轮数据，还会让成绩偏低。
        WHY 断言操作数 >= 1：`operations: []` 会被 Schema 判非法
        （见 test_schema.py 的 test_empty_operations）。这里把它单独点出来，
        是为了失败时能直接看到"随机采样器采到了 0 个操作"，
        而不是一句笼统的"处方非法"。
        WHY 断言 <= 3：`max_ops` 默认 3，与 LLM 臂的处方规模约束一致。
        随机臂若一次开十几个操作，两个臂的"动作量"就不可比了 ——
        这条断言守的其实是实验公平性。
        """
        for r in range(1, 6):
            rx = random_doctor.sample_prescription(self.rng, r, self.patterns)
            self.assertEqual(validate_prescription(rx), [])
            self.assertGreaterEqual(len(rx["operations"]), 1)
            self.assertLessEqual(len(rx["operations"]), 3)

    def test_rule_dead_channels(self):
        """三个块按死通道率排序：0.30 先动、0.05 次之、0.001 保持不动。

        WHY 用手写的 diag 而不是真实模型的诊断报告：这条用例考的是**规则**
        （排序 + 阈值 + 最多两个操作），不是诊断模块。手写字典把三个等级直接摆明，
        断言也就能写成"第一个必须是 mid*"这种一眼可读的形式。
        WHY 三个块刻意分居阈值两侧：dec1（0.001）证明"远低于阈值的块不许动"，
        mid（0.30）证明"远高于阈值的块一定要动"，enc1（0.05）则钉住阈值的**量级** ——
        DEAD_THRESHOLD 若从 0.02 被改成 0.1，enc1 会被漏掉，这条断言立刻失败。
        （至于 `<` 与 `<=` 的边界差，本用例覆盖不到：没有样本正好落在 0.02 上。）
        WHY `pats[0] == "mid*"` 而不是 assertIn：顺序就是规则医生的语义
        （死得最多的优先），用 assertIn 等于放弃这条最关键的性质。
        """
        diag = {"activation": {
            "enc1.2": {"dead_ratio_eps": 0.05, "per_channel_max": [0.1, 0.2]},
            "mid.2": {"dead_ratio_eps": 0.30, "per_channel_max": [0.0, 0.3]},
            "dec1.2": {"dead_ratio_eps": 0.001, "per_channel_max": [0.5, 0.6]},
        }}
        rx = rule_doctor.prescribe(diag, 1)
        # 规则医生写错参数同样要被挡下：对照臂不享受任何特殊待遇。
        self.assertEqual(validate_prescription(rx), [])
        pats = [o["pattern"] for o in rx["operations"]]
        self.assertEqual(pats[0], "mid*")          # 死通道最多的块优先
        self.assertIn("enc1*", pats)               # 超过阈值的次优先
        self.assertNotIn("dec1*", pats)            # 未达阈值的不动

    def test_rule_no_dead_channel_fallback(self):
        """没有块越过死通道阈值时，必须兜底做一次**轻度**增益调整，并选中离散度最大的块。

        WHY 必须有兜底：`prescribe` 末尾会调用 `assert_valid`，而 Schema 要求
        operations 非空 —— 若规则医生在"觉得没病"的那一轮直接返回空处方，
        它会抛异常、整轮就此中断。对照臂被自己的保守拖垮之后，比较的就不再是
        "规则 vs LLM"，而是"哪边更会偷懒"。所以这个分支是公平性设计，不是随手加的。
        WHY 期望选中 enc2*：兜底按 `_spread = max/mean` 排序 ——
        enc2 的 [1.0, 10.0] 离散度（≈1.8）远大于 dec1 的 [1.0, 1.1]（≈1.05），
        说明"少数通道特别活跃、其余几乎不动"，正是轻度调增益最安全的靶点。
        WHY 断言 op 必须是 gn_gain_rescale：没有病灶时的兜底动作必须"轻量"。
        若兜底去剪枝或重置，对照臂就会凭空多出破坏性操作，比较失去意义。
        """
        diag = {"activation": {
            "enc2.2": {"dead_ratio_eps": 0.0, "per_channel_max": [1.0, 10.0]},
            "dec1.2": {"dead_ratio_eps": 0.0, "per_channel_max": [1.0, 1.1]},
        }}
        rx = rule_doctor.prescribe(diag, 2)
        self.assertEqual(validate_prescription(rx), [])
        self.assertEqual(rx["operations"][0]["op"], "gn_gain_rescale")
        self.assertEqual(rx["operations"][0]["pattern"], "enc2*")  # 离散度最大的块


if __name__ == "__main__":
    unittest.main()
