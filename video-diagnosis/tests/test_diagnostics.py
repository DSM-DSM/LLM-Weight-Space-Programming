"""诊断模块测试：报告结构、死通道检测、抖动指标、最差样本。

诊断模块为什么需要专门一组测试
------------------------------
`neurosurg.diagnostics` 是闭环的第一步（体检），它给 LLM / 规则医生看的不是图片，
而是一份**纯数字报告**。它的危险不在于抛异常，而在于"报告看起来正常、
其实测错了东西"：死通道率算错会让医生去重置健康通道，最差样本排序错会让
LLM 对着轻灾区开方。所以本文件照着模块自己的三条约束来写：

    报告结构  —— 医生依赖的几类信号一个都不能少，且字段长度必须受控
    死通道    —— 从**前向**制造真实死通道，验证 hook→归约→判死这条完整链路
    抖动/最差 —— 这两个指标直接进提示词，判据写错就等于让 LLM 看错重点

一个共同的设计选择
------------------
这里尽量"造一个真的坏模型"（把卷积权重清零）而不是"伪造一个诊断字典"。
伪造字典只能测到后半段的排序与除法；造真的坏模型才能覆盖 hook 注册、
通道维归约、阈值判死这一整条链 —— 而那恰好是最容易出错的部位。
"""

import unittest

import torch

from neurosurg.diagnostics import (build_report, collect_activation_stats,
                                   temporal_jitter, worst_samples)
from neurosurg.models import MiniSimVP


class TestDiagnostics(unittest.TestCase):
    """四类信号各一条用例：报告结构、死通道、帧间抖动、最差样本。

    四条都从"真实前向"出发，不接受伪造的中间结果 —— 理由见模块 docstring 末段。
    """

    def setUp(self):
        """建一个小模型与一批固定输入（形状固定，断言才能写死）。"""
        # 固定种子：worst_samples / 抖动都依赖随机输入，"偶发全不相等"会掩盖真问题。
        torch.manual_seed(0)
        # 每个用例都重建模型：test_dead_channel_detection 会**真的把卷积权重清零**，
        # 若共享实例，后续用例就在一个残废模型上跑 —— 诊断结果仍"看起来正常"，
        # 但测的已经不是原本那个模型了。这类跨用例污染是最难查的一类假通过。
        self.model = MiniSimVP(base=8)

    def test_report_keys(self):
        """build_report 必须一口气给出医生依赖的那几类信号，且奇异值谱长度受控。

        WHY 逐个 assertIn 而不是比较整个 dict：报告里还有 loss、jitter_max 等字段，
        将来也可能追加新的信号。这里要守的是"医生要用的那几类一个都不能少"，
        而不是"字段集合从此冻结"—— 后者会让每次增加信号都变成改测试。
        WHY 专门断言 top_sv 长度为 5：这是报告里唯一"带长度"的字段，
        且它的长度直接决定提示词的 token 体积。取 0 说明 SVD 没跑；
        取全部奇异值则会让报告膨胀，把别的信号挤出提示词预算。
        WHY 点名 "enc1.0"：conv_block 的 index 0 是 Conv2d，它必须出现在
        modules 里 —— 这条断言把"报告键名"与"模型的块命名约定"钉在了一起。
        """
        x = torch.rand(4, 4, 64, 64)
        y = torch.rand(4, 8, 64, 64)
        rep = build_report(self.model, x, y)
        for k in ("params", "modules", "activation", "grad_l2", "worst", "jitter_mean"):
            self.assertIn(k, rep)
        self.assertIn("enc1.0", rep["modules"])  # 卷积模块有奇异值谱
        self.assertEqual(len(rep["modules"]["enc1.0"]["top_sv"]), 5)
        # 激活统计不能为空：空字典会让下游"按 ReLU 名匹配"的操作全部静默 skipped。
        self.assertGreater(len(rep["activation"]), 0)

    def test_dead_channel_detection(self):
        """把 stem 卷积权重清零后，stem 的 ReLU 必须被判定为**100% 死**。

        WHY 用"清零权重 + 真实前向"而不是伪造统计字典：这是从模型本身制造死通道，
        验证的是 hook 注册 → 逐通道归约 → 阈值判死这整条链。伪造字典只能测到最后那段除法。
        WHY 期望 dead_ratio_strict 精确等于 1.0：零卷积（且无 bias）⇒ 输出恒为 0
        ⇒ 过 ReLU 仍恒为 0 ⇒ 每通道最大激活都是 0 < 1e-6，因此是**全死**而非"大概全死"。
        这个数会被处方拿去定 reset 的命中集合，差一点就会改掉受影响的通道。
        WHY 再核一遍 per_channel_max：若比率实现写错（例如分母用了通道数平方），
        单看这一个数可能凑巧等于 1.0。两条一起断言，才能同时确认
        "判定结论正确"与"判定依据正确"。
        """
        # 把 stem 卷积权重清零 -> stem 的 ReLU 全死
        self.model.stem[0].weight.data.zero_()
        stats = collect_activation_stats(self.model, torch.rand(2, 4, 64, 64))
        stem_stats = stats["activation"]["stem.2"]
        self.assertEqual(stem_stats["dead_ratio_strict"], 1.0)
        self.assertTrue(all(v < 1e-6 for v in stem_stats["per_channel_max"]))

    def test_temporal_jitter(self):
        """常数视频的抖动必须≈0，随机视频必须 >0 —— 防"jitter 恒返回 0"的假信号。

        WHY 常数张量取 0.5 而不是全零：全零时，一个偷懒写成"直接返回 pred.mean()"
        的实现也会得到 0，测试照样通过；换成常数 0.5，那种实现会返回 0.5，立刻暴露。
        这是"用一个非平凡输入让假实现无法蒙混"的典型手法。
        WHY 常数侧卡 1e-9 而不是 == 0：常数张量的帧间差分精确为 0，
        保留极小容差是为了将来若改成"先去均值再差分"不会被浮点噪声误伤。
        WHY 随机侧只断言 > 0：这条要排除的是"实现永远返回常数 0"（例如把时间维
        索引写死，只比较第 0 帧与自己）。具体数值随帧数与随机种子变化，
        写死它会变成一条既脆弱又没有额外信息量的断言。
        """
        const = torch.full((1, 8, 64, 64), 0.5)
        self.assertLess(temporal_jitter(const)["jitter_mean"], 1e-9)
        rnd = torch.rand(1, 8, 64, 64)
        self.assertGreater(temporal_jitter(rnd)["jitter_mean"], 0.0)

    def test_worst_samples(self):
        """最差样本：条数、降序、索引合法性，三件事一起断言。

        WHY 条数必须恰好等于 k：k 是报告体积的控制参数（默认 8，这里显式给 3）。
        若实现忽略 k 返回全部样本，逐样本 MSE 会把提示词撑爆，
        而字段名没变、格式没变，从日志上根本看不出异常。
        WHY 断言降序：报告是给医生"看重灾区"的，顺序一变，语义就从
        "最差在前"退化成"随便排"，LLM 会拿次差样本当主要病灶去开处方。
        这条断言等价于在锁"报告语义"，而不只是锁数据结构。
        WHY 断言索引范围：index 是回到原始数据的唯一线索，
        越界索引（尤其 Python 的负索引）在后续可视化里会静默取到错误的帧。
        """
        x = torch.rand(6, 4, 64, 64)
        y = torch.rand(6, 8, 64, 64)
        w = worst_samples(self.model, x, y, k=3)
        self.assertEqual(len(w["worst"]), 3)
        # 用"列表等于自身降序排列"来表达"已排序"，比逐对比较更能一眼看出意图。
        mses = [e["mse"] for e in w["worst"]]
        self.assertEqual(mses, sorted(mses, reverse=True))  # 从最差到次差
        self.assertTrue(all(0 <= e["index"] < 6 for e in w["worst"]))


if __name__ == "__main__":
    unittest.main()
