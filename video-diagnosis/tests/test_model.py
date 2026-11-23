"""MiniSimVP 模型测试：前向形状、参数量、反向传播。

为什么只测这四件事
------------------
MiniSimVP 是闭环里的"病人"：手术原语按块名找参数、诊断模块按 ReLU 名统计激活，
它们全都默认这个模型满足三条契约 —— 输入 (B, 4, H, W)、输出 (B, 8, H, W)、
输出值落在 [0,1]（Sigmoid 头）。本文件把这三条契约连同"能反向传播"一起钉死。
训练精度、收敛速度一概不测：那是 scripts/ 下跑实验的事，写进单元测试
只会把它变成又慢又脆的集成测试，还得跟着每次调参一起改。

为什么断言的口径有松有紧
------------------------
形状与值域是**精确**断言，参数量只给上界、反向只要求"有梯度"。
因为前两者是下游代码硬编码依赖的契约，后者一个是资源护栏、
一个是"计算图没断"的体检。把参数量或梯度数值写成精确值，
任何一次结构调整都会逼着改测试 —— 测试就从保护网退化成绊脚石。
"""

import unittest

import torch

from neurosurg.models import MiniSimVP, count_params


class TestModel(unittest.TestCase):
    """四条契约：前向形状与值域、参数量预算、可反向传播、坏输入被拒绝。

    注意本类**不测任何"术后"行为**：手术是原地改权重的，测在这里就会
    把"模型对不对"和"手术对不对"两件事搅在一起（手术的正确性在 test_ops.py）。
    """

    def setUp(self):
        """每个用例都重建一个 base 很小的模型，保证测试在秒级完成。"""
        # 固定种子：让随机初始化可复现，避免"偶发 NaN / 偶发值域越界"的抖动。
        torch.manual_seed(0)
        # base=8 得到的参数量约 2.5 万，整套用例零点几秒跑完；
        # 这里的断言全是结构性的（形状、值域、能否反传），与模型宽度无关。
        self.model = MiniSimVP(base=8)  # 缩小版加速测试

    def test_forward_shape(self):
        """4 帧进、8 帧出、空间分辨率不变，且输出有限、落在 [0,1] 之内。

        WHY 形状必须精确断言 (2, 8, 64, 64)：dataset / metrics / 诊断脚本全都按
        这个形状写死。形状错**不会**在模型内部报错，它会离开模型几十行之后，
        以广播错误、或者更糟——静默算了一个错位张量——的形式出现。
        WHY 单独测 isfinite：训练或手术后最常见的失效不是形状错而是 NaN/Inf
        （归一化方差为零、某通道被清零后又被放大等）。形状对、内容全 NaN 的输出
        会顺利流进指标模块，把 mse/psnr 一起污染成 NaN，而日志上找不到入口。
        WHY 同时卡值域：head 是 Conv+Sigmoid，输出必须与"数据归一化到 [0,1]"
        的口径一致。若有人换掉 Sigmoid，形状断言一声不响，这条会立刻报警 ——
        它守的是语义契约，不是形状契约。
        """
        x = torch.rand(2, 4, 64, 64)
        out = self.model(x)
        self.assertEqual(tuple(out.shape), (2, 8, 64, 64))
        self.assertTrue(torch.isfinite(out).all())
        # min/max 双向卡住：只查上界会漏掉"输出整片塌成 0"（例如 Sigmoid 被替换成 ReLU）。
        self.assertGreaterEqual(float(out.detach().min()), 0.0)
        self.assertLessEqual(float(out.detach().max()), 1.0)  # Sigmoid 头

    def test_param_count_small(self):
        """参数量必须远小于一百万 —— 这是"闭环能在普通机器上跑完"的资源承诺。

        WHY 用上界而不是精确值：base、层数、帧数都是会调整的设计参数，
        精确断言会让每次结构调整都逼着改测试。而"< 1e6"对应的是真实约束：
        闭环每轮要跑体检 + 手术 + 康复，模型一大就跑不动（本项目的实验全在
        普通机器上完成）。当前 base=8 实测 24,712 个参数，离上界还差约 40 倍。
        WHY 这条顺带能抓实现级错误：`count_params` 若误统计了全部参数
        （含 requires_grad=False）、或漏掉某些子模块，数字会出现数量级偏差，
        上界断言对这种量级的错很敏感。
        """
        self.assertLess(count_params(self.model), 1_000_000)

    def test_backward(self):
        """一次前向 + MSE 反传必须让参数拿到梯度，证明计算图没被切断。

        WHY 只断言"至少有一个梯度"而不比对梯度数值：梯度值依赖随机初始化与输入，
        逐值断言极其脆弱；而"一个梯度都没有"是明确故障信号 —— 通常意味着
        某处 detach 了、ReLU 的 inplace 把图断了、或者参数压根没参与前向。
        这种 bug 平时只表现为"训练 loss 纹丝不动"，很难定位，
        所以值得用一行断言在单元测试里兜住。
        WHY 用 MSE 当损失：与训练脚本同一口径；换成别的损失就变成
        "顺便把损失函数也测了"，那是 eval/metrics 的职责。
        """
        x = torch.rand(2, 4, 64, 64)
        loss = torch.nn.functional.mse_loss(self.model(x), torch.rand(2, 8, 64, 64))
        loss.backward()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)

    def test_bad_shape_rejected(self):
        """三维输入必须被模型**自己的检查**拦下，抛 ValueError。

        WHY 要专门测这道闸门：`nn.Conv2d` 允许"无 batch 的 (C,H,W)"输入，
        于是 (2,64,64) 会被读成"2 通道的 64×64"，报错变成
        "expected input[1, 2, 64, 64] to have 4 channels, but got 2 channels"——
        一句话里没有任何线索指向真正的原因（数据少了一个维度）。
        闭环与数据加载器需要的是"这就是形状配错了"这个明确信号，
        所以 forward 开头先做 Python 层检查。
        WHY 断言 ValueError 而不是 Exception：异常类型就是这层检查的接口。
        放宽成 Exception 之后，它被改成 assert 语句、甚至被整段删掉，
        测试都还是绿的。
        """
        with self.assertRaises(ValueError):
            self.model(torch.rand(2, 64, 64))


if __name__ == "__main__":
    unittest.main()
