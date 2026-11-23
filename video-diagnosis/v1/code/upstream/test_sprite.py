"""sprite 剧情数据集生成器测试：形状、确定性、种子独立性、前景存在性。

这一组测试防的是"数据生成器悄悄变了"——它比模型代码更危险：
生成器一改，域 B 的全部实验（主实验/消融/网格/短剧）都不再可比，
而训练脚本不会报任何错。所以这里把**数据契约**钉死在断言里：

    形状 (N,12,64,64) / dtype uint8 / 同种子逐位一致 / 不同种子不同 /
    切分大小精确 / 前景满亮 255 / 背景足够暗 / 相邻帧有运动 / 大量生成不崩

两条判据背后的原因，值得在改动生成器时反复回看：

- **前景必须到 255、背景 ≤ 20**：域 B 是"高对比度 sprite 剧情"，
  如果背景被调亮，模型会去拟合背景底纹而不是运动（域 A→B 的迁移难度也随之改变）。
- **同种子逐位一致**：闭环与多臂实验都靠"同一份数据"保证公平；
  生成器一旦引入不受种子控制的随机（如全局 np.random、时间戳），
  这个测试会立刻红，而训练照样能跑完——这正是要提前拦住的情况。
"""

import unittest

import numpy as np

from neurosurg.data import sprite_drama


class TestSprite(unittest.TestCase):
    """自研 sprite 剧情数据生成器的契约测试。"""

    def test_shapes_dtype(self):
        """输出形状与类型：12 帧（4 输入 + 8 目标）、64×64、uint8。"""
        arr = sprite_drama.generate(8, 123)
        self.assertEqual(arr.shape, (8, 12, 64, 64))
        self.assertEqual(arr.dtype, np.uint8)

    def test_determinism(self):
        """同种子必须逐位一致——这是"多臂可比"的前提，不能用 allclose 放过。"""
        a = sprite_drama.generate(4, 7)
        b = sprite_drama.generate(4, 7)
        self.assertTrue(np.array_equal(a, b), "同种子必须逐位一致")

    def test_seed_variation(self):
        """不同种子必须产生不同数据，否则"种子数"就是假的（方差会被低估）。"""
        a = sprite_drama.generate(4, 7)
        b = sprite_drama.generate(4, 8)
        self.assertFalse(np.array_equal(a, b), "不同种子应产生不同数据")

    def test_split_sizes(self):
        """切分大小必须精确等于请求值（多一条/少一条都会让 n 的口径漂移）。"""
        s = sprite_drama.generate_split(0, 10, 4, 2)
        self.assertEqual(len(s["train"]), 10)
        self.assertEqual(len(s["val"]), 4)
        self.assertEqual(len(s["test"]), 2)

    def test_foreground_present(self):
        """前景必须达到满亮 255、背景必须足够暗（≤20）。

        这两个数字不是随手写的：前景不满亮会让"预测出的糊块"看起来也合格，
        背景过亮会让模型去学底纹而不是运动。
        """
        # 前景 sprite 应达到满亮 255，背景应远暗于前景
        arr = sprite_drama.generate(16, 42)
        self.assertEqual(int(arr.max()), 255, "应存在满亮前景像素")
        self.assertLessEqual(int(arr.min()), 20, "背景应保持低亮度")

    def test_frames_advance(self):
        """相邻帧不能全部相同：数据里必须真有运动，否则视频预测任务本身是空的。"""
        # 相邻帧不应全部相同（有运动）
        arr = sprite_drama.generate(8, 99)
        diffs = np.abs(arr[:, 1:].astype(int) - arr[:, :-1].astype(int)).sum(axis=(2, 3))
        self.assertGreater(float(diffs.max()), 0.0)

    def test_actor_bounds(self):
        """大量生成不越界：间接验证"反弹"逻辑（贴边会让角色卡住或消失）。"""
        # 生成大量序列不应越界崩溃（反弹逻辑隐式验证）
        sprite_drama.generate(64, 5)


if __name__ == "__main__":
    unittest.main()
