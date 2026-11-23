"""指标测试：已知性质（恒等输入、极端输入、SSIM 合理性）。

为什么指标值得单独写一组"性质测试"
----------------------------------
三个指标都是公式直译，代码短到看不出问题，但正因如此，它们出错时**极其安静**：
MSE 漏掉平方仍然是个正数；PSNR 的系数 10 写成 20（那是电压口径）结果依旧"越大越好"；
SSIM 的窗口不做归一化会让分数整体偏高。这些错误都不抛异常，只让报告里的数字
整体偏移一个方向 —— 恰好足以把"方法有效"这个结论推去任意一边。

所以本文件不追求覆盖率，而是钉死三类**能手算**的锚点：
    恒等点   自己比自己（MSE=0 / PSNR=+inf / SSIM≈1）
    最坏点   全 1 对全 0（MSE=1 / PSNR=0）
    结构敏感度 随机噪声 vs 平场（SSIM 必须明显远离 1）
再加两条接口约束：形状不一致必须报错；`evaluate_batch` 的键集合必须精确。
"""

import unittest

import torch

from neurosurg.eval.metrics import evaluate_batch, mse, psnr, ssim


class TestMetrics(unittest.TestCase):
    """只用"能手算"的输入测指标：恒等、最坏、以及结构敏感度。

    刻意不测"某个 pred 应该得到 0.873"这类快照值：那只是把当前实现的行为
    抄进测试，实现错了它也跟着一起错。下面每条断言背后都有一句"为什么这个数是可推的"。
    """

    def test_identity(self):
        """与自身比较：MSE 精确为 0、PSNR 为 +inf、SSIM 接近 1。

        WHY 三条一起断言：它们在报告里是并排写的，量纲完全不同，
        恒等点也各不相同（0 / +inf / 1）。三条同时成立，才说明"同一张图"
        在任何指标下都被判成完美；只看其中一条会漏掉另一条在边界上的行为
        （最典型的就是 MSE=0 时 PSNR 是否除零崩掉）。
        WHY PSNR 断言 inf 而不是"一个很大的数"：只要差值小到让 fp32 的 MSE
        下溢成 0（把同一份张量既当预测又当目标时就是这种情形），PSNR 就会落到
        这个分支。让它返回 +inf 而不是抛除零错，才不至于把一次"完美复现"
        变成一次崩溃 —— 闭环里 PSNR 只用于展示，没有理由让它有能力打断流程。
        """
        x = torch.rand(2, 8, 64, 64)
        # MSE 是精确量：同一个张量相减恒为 0，允许零容差。
        self.assertEqual(mse(x, x), 0.0)
        # PSNR = 10·log10(data_range²/MSE)；MSE=0 时取极限 +inf（显式处理，不是浮点溢出）。
        self.assertEqual(psnr(x, x), float("inf"))
        # SSIM 由高斯窗卷积与浮点除法构成，恒等情形也只能到"接近 1"，故留 0.999 余量。
        self.assertGreater(ssim(x, x), 0.999)

    def test_extreme(self):
        """全 1 对全 0：MSE=1、PSNR=0，把两个公式的最坏点钉死。

        WHY 用这对极端输入：它是唯一能**手算**的取值点 —— 差值恒为 1，
        平方后均值仍是 1。而 PSNR = 10·log10(1/1) = 0 正好落在量纲分界上，
        因此这一条同时验了两件事：系数是 10（不是 20，避免把图像指标写成电压指标）、
        以及 data_range 的默认值 1.0（与数据归一化到 [0,1] 的口径一致）。
        WHY 用 assertAlmostEqual：结果经过 log10 与浮点运算，不该要求逐位相等。
        """
        a = torch.ones(1, 8, 64, 64)
        b = torch.zeros(1, 8, 64, 64)
        self.assertAlmostEqual(mse(a, b), 1.0)
        self.assertAlmostEqual(psnr(a, b), 0.0)  # 10*log10(1/1)=0

    def test_ssim_sanity(self):
        """随机噪声 vs 平场：SSIM 必须明显小于 1 —— 防的是"SSIM 恒等于 1"这种隐性失效。

        WHY 阈值放到 0.5 这么宽：这条断言不校验精确数值，它排除的是几种
        最隐蔽的实现错误 —— 高斯窗忘了归一化（Σw≠1，局部均值被整体缩放成常数）、
        或用 E[x²] 代替 E[x²]−μ²（方差恒为正的大数，比值被推向 1）。
        出错时 SSIM 会一路给出 0.9+，看上去"模型很好"，实际完全没在度量结构相似性。
        """
        # 相同图 SSIM=1；噪声 vs 平图应明显小于 1
        flat = torch.full((1, 8, 64, 64), 0.5)
        noise = torch.rand(1, 8, 64, 64)
        # 只卡上界、不设下界：随机噪声与常数的结构相似度本就趋近最小值，
        # 把"具体多小"写死，换个随机种子就可能晃出边界（无意义的脆弱断言）。
        self.assertLess(ssim(noise, flat), 0.5)

    def test_ssim_shape_mismatch(self):
        """形状不一致必须抛 ValueError，而不是交给 torch 广播去处理。

        WHY 不让广播兜底：64×64 对 32×32 在相减时确实会报错，但那是 torch 的
        RuntimeError，报错文案与"指标口径配错"毫无关系；更危险的是
        (1,8,64,64) 对 (1,8,1,64) 这类**可广播**形状 —— 它会算出一个
        看起来完全正常的 SSIM，而实际上是把一张图的行复制了 64 遍在做比较。
        实现里第一行就显式比对 shape，就是为了让这两类错误都在入口炸掉。
        """
        with self.assertRaises(ValueError):
            ssim(torch.rand(1, 8, 64, 64), torch.rand(1, 8, 32, 32))

    def test_evaluate_batch_keys(self):
        """evaluate_batch 的键必须**恰好**是 {mse, psnr, ssim}。

        WHY 用 set 相等而不是逐键 assertIn：多一个键或改一个名，
        下游按名取值的聚合脚本会静默变成 KeyError；更常见的是取到 None
        之后一路传成 NaN，直到画图时才发现——那时已经很难回溯。
        键名是脚本之间的接口约定，值得精确锁死。
        WHY 断言里**没有** lpips：它是惰性导入的可选依赖，
        默认必须不出现，否则没装 lpips 的环境会直接崩在这行。
        "恰好这三个"同时也就守住了这条可选依赖的边界。
        """
        x = torch.rand(2, 8, 64, 64)
        m = evaluate_batch(x, x)
        self.assertEqual(set(m), {"mse", "psnr", "ssim"})


if __name__ == "__main__":
    unittest.main()
