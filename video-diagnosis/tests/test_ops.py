"""手术操作库测试：恒等性、稀疏度精确性、作用域隔离、越界拒绝。

为什么这组测试的分量比一般单元测试重
------------------------------------
`neurosurg.ops.*` 里的六个原语**直接改写模型权重**：没有计算图、没有撤销、没有备份。
它们出错的方式通常不是抛异常，而是"悄悄多改了一点"，而实验结论恰恰建立在
"只改了这一点"之上（项目历史上真发生过"康复范围泄漏"，见 `ops/registry.py` 的注释）。
所以下面四类断言各自对应一类真实失效：

    恒等性  —— 参数不该变的时候必须**逐位**不变（用 torch.equal，不是 allclose）
    精确性  —— 剪枝条数必须严格等于 round(x.numel() × sparsity)
    作用域  —— 只动 pattern 命中且语义上该动的参数（bias / 1 维参数一律不许碰）
    拒绝路径 —— 越界输入必须抛 ValueError，而不是"尽力而为地改一下"

前三类防"改多了"，第四类防"该拒绝却硬改"。手术之所以能被信任，靠的就是这四条一起成立。
"""

import unittest

import torch
from torch import nn

from neurosurg.models import MiniSimVP
from neurosurg.ops.lowrank import svd_lowrank
from neurosurg.ops.prune import magnitude_prune
from neurosurg.ops.registry import owner_conv_of_relu
from neurosurg.ops.rescale import gn_gain_rescale, weight_scale
from neurosurg.ops.reset import reset_channels
from neurosurg.ops.surgery import apply_prescription
from neurosurg.ops.unfreeze import selective_unfreeze, unfreeze_all
from neurosurg.schema import PrescriptionError


def snapshot(model):
    """把当前全部参数按名克隆一份，作为"动刀之前"的对照基线。

    WHY 必须 `.detach().clone()`，三件事缺一不可：
      · clone：手术原语用的是 `mul_()`、`flat[idx] = 0.0` 这种**原地写**，
        直接引用会被一起改掉 —— 那种"快照没拍住"的测试会永远通过，等于没测；
      · detach：参数带 requires_grad，clone 结果仍挂计算图，
        后面只是做数值比较，不该把梯度世界混进来；
      · 按名建 dict：断言时可以沿 `named_parameters()` 逐个查名字，
        失败的报错信息里就能直接写出**是哪一个参数**被误改。
    """
    return {n: p.detach().clone() for n, p in model.named_parameters()}


class TestOps(unittest.TestCase):
    """每个原语至少验证三件事：改对了、没多改、坏输入会拒绝。

    这里刻意不测"手术之后精度有没有提升"——那是闭环/评测脚本的事。
    本文件只保证原语的**力学性质**：改动的范围与数量可预测、可复现。
    """

    def setUp(self):
        """每个用例都从同一个固定种子的小模型开始（断言才可复现）。"""
        # 固定种子：reset_dead_units 的重初始化是随机采样，没有固定种子就无法逐位比对。
        torch.manual_seed(0)
        # 每个用例都重建模型（而不是类级共享）：上一条用例的剪枝/冻结状态
        # 一旦泄漏到下一条，断言就会在"已经被动过"的模型上成立，失败原因极难辨认。
        # base=8 只为跑得快：所有断言都是结构性的（谁变了、变了几条），与宽度无关。
        self.model = MiniSimVP(base=8)

    # ---- 恒等性：scale=1.0 必须逐位不变 ----
    def test_weight_scale_identity(self):
        """scale=1.0 是恒等操作，全模型参数必须**逐位**不变。

        WHY 用 torch.equal 而不是 allclose：闭环要跑很多轮，每轮都做一次手术。
        "看着没变但差了 1e-7" 会在几十轮里累积成可观的漂移，让"未手术臂"与
        "手术臂"在数值上不再可比。allclose 放过的东西正是这种慢性污染。
        WHY 用 '*' 匹配整个模型：恒等性必须对所有参数一律成立 ——
        包括 bias 与 1 维的 GroupNorm 增益。只要有一个参数被漏判，
        就说明匹配逻辑或乘法实现里藏了例外分支。
        """
        snap = snapshot(self.model)
        weight_scale(self.model, "*", 1.0)
        for n, p in self.model.named_parameters():
            # 断言里带参数名：一旦失败能立刻说出"是哪个张量没被正确乘 1.0"。
            self.assertTrue(torch.equal(p.detach(), snap[n]), f"{n} 被意外改动")
    def test_gn_gain_identity(self):
        """增益缩放取 scale=1.0 时同样必须逐位不变，且不许顺手碰到别的参数。

        WHY 这里能合法地用 torch.equal：浮点乘 1.0 是**精确**运算，
        不存在"理论上等价、实际差一个 ulp"的借口；一旦不等，就说明实现里
        多做了别的动作（比如顺手置零 bias，或把 γ 和 β 一起乘了）。
        WHY 断言"全部参数"而不只是 γ：这个原语最大的风险恰恰不在 γ 上，
        而在它**越界**去动卷积核或 bias。把"没变"这条性质扩大到全模型，
        作用域越界就会立刻暴露。
        """
        snap = snapshot(self.model)
        gn_gain_rescale(self.model, "*", 1.0)
        for n, p in self.model.named_parameters():
            self.assertTrue(torch.equal(p.detach(), snap[n]), f"{n} 被意外改动")

    # ---- 作用域隔离：只动该动的 ----
    def test_gn_gain_scope(self):
        """pattern 写 'mid*' 时，只有 mid 块的归一化增益能动，别处一个 bit 都不许变。

        WHY 单独点名 "mid.1.weight"：按 conv_block 的硬约定，
        块内 index 1 就是 GroupNorm（见 models/minisimvp.py），它的 weight 是
        逐通道增益 γ。这条断言把"块名 → 子模块 → 具体参数"这条链路钉死了，
        日后再改 conv_block 的子模块顺序，这条测试会立刻炸——这正是它存在的意义。
        WHY 对 γ 用 allclose、对其他参数用 equal：
        γ 真的被乘了 0.5，浮点误差是允许的；而"没被命中的参数"应当分毫未动，
        差一点就说明匹配范围泄漏了（例如实现改成"先按 pattern 找模块、再把该模块
        下所有参数递归算进去"，mid.0.weight 就会被顺带乘上）。
        """
        snap = snapshot(self.model)
        gn_gain_rescale(self.model, "mid*", 0.5)
        for n, p in self.model.named_parameters():
            if n == "mid.1.weight":  # mid 块的 GroupNorm gain
                self.assertTrue(torch.allclose(p.detach(), snap[n] * 0.5))
            else:
                # 含 mid 块内的卷积与 ReLU（ReLU 无参数）以及其余所有块：
                # 都必须逐位不变，这是"作用域"这个概念的最小可验证形式。
                self.assertTrue(torch.equal(p.detach(), snap[n]), f"{n} 不应被改动")

    def test_prune_scope_and_exactness(self):
        """剪枝必须同时满足两条：作用域外的参数不动，作用域内零的个数**严格**为 round(n×0.25)。

        WHY 断言"精确的零个数"而不是"大概稀疏了"：magnitude_prune 刻意采用
        `topk(largest=False)` 取 k 个索引，而不是"|w| < 阈值"。
        阈值写法有两个致命歧义 —— 全等初始化（例如 GN 增益全为 1）时会把整张量剪光；
        阈值压在并列值上时剪掉几条取决于浮点细节，不可复现。
        所以"零的条数 == round(numel × sparsity)"正是那个设计决定的**可观测后果**，
        它一变，就说明实现被改回了阈值写法。
        WHY 把 bias / 1 维参数单独拎出来断言：剪 bias 或 GN 增益没有"稀疏化"语义
        （把 γ 剪成 0 等于关掉整路缩放），约定是跳过。这条 else 分支守的就是这个约定。
        """
        snap = snapshot(self.model)
        magnitude_prune(self.model, "enc*", 0.25)
        for n, p in self.model.named_parameters():
            if n.startswith("enc") and p.dim() >= 2:
                # 与 prune.py 里的实现同款取整：round 而不是 floor，
                # 断言必须复刻同一个口径，否则 0.25×numel 出现 .5 时会对不上。
                k = int(round(p.numel() * 0.25))
                zeros = int((p.detach() == 0).sum())
                self.assertEqual(zeros, k, f"{n} 剪枝数不精确: {zeros} != {k}")
            else:
                # 含 enc 块的 bias 与 1 维参数，以及完全在作用域外的其他块。
                self.assertTrue(torch.equal(p.detach(), snap[n]), f"{n} 不应被改动（含 bias/1 维参数）")

    def test_prune_rejects_bad_sparsity(self):
        """sparsity 超出 [0,1) 必须抛 ValueError，而不是"钳一下接着剪"。

        WHY 这条比看上去重要：sparsity=1.5 若被静默钳到 1.0，等价于把整层权重清零，
        模型直接废掉；若钳到 0.9，则实验记录里的"剪了 150%"与实际行为完全不符。
        静默纠正比直接报错危险得多 —— 报错至少会让执行层把它记成 skipped。
        """
        with self.assertRaises(ValueError):
            magnitude_prune(self.model, "*", 1.5)

    def test_prune_rejects_bad_pattern(self):
        """pattern 匹配不到任何 dim>=2 参数时必须报错，不能"成功执行了 0 条剪枝"。

        WHY：处方是 LLM 写的，`dec9*` 这类笔误很常见（块名只到 dec2）。
        如果静默返回"剪了 0 个"，日志里这条操作看起来完全正常，
        统计时就会被当成"剪枝无效"—— 一个笔误就此变成一个错误结论。
        抛 ValueError 后由执行层记 skipped，原因会落进 JSONL，可以复盘。
        """
        with self.assertRaises(ValueError):
            magnitude_prune(self.model, "nonexistent*", 0.1)

    # ---- 死单元重置：只动指定通道 ----
    def test_reset_channels(self):
        """重置 [0,3] 两个通道：这两个必须变，其余 6 个必须逐位不变。

        WHY 用独立的小 Conv2d(4→8) 而不是 self.model：这里要数的是**通道**，
        8 个通道的小卷积能让人一眼算清"该变 2 个、不该变 6 个"，
        换成模型里的真实层就得先推理通道数，断言的可读性会崩。
        WHY 权重与 bias 都要断言：
          · 权重：[0]/[3] 必须变（重初始化），其余通道逐位不变（不能整层重来）；
          · bias：被重置的两个通道必须**恰好为 0**，其余不变。
        第二点是 reset.py 的明确约定（让新通道从"中性"状态开始），
        如果只测权重，bias 没清零这种 bug 会一直藏着。
        WHY 用 assertFalse(equal) 而不是 assertNotEqual：需要证明的是"确实被重采样了"，
        而不是"某个元素碰巧不同"—— 逐位比较整个通道才是这个原语的真实语义。
        """
        conv = nn.Conv2d(4, 8, 3, padding=1)
        wrapper = nn.Sequential(conv)
        snap = conv.weight.detach().clone()
        bias_snap = conv.bias.detach().clone()
        reset_channels(wrapper, "0", [0, 3])
        # 被点名的通道：必须是被重初始化过的新值（随机重采样，几乎不可能等于旧值）。
        self.assertFalse(torch.equal(conv.weight.detach()[0], snap[0]))
        self.assertFalse(torch.equal(conv.weight.detach()[3], snap[3]))
        for c in range(8):
            if c not in (0, 3):
                # 没被点名的通道一个元素都不许动（防止实现里写成了"整层重初始化"）。
                self.assertTrue(torch.equal(conv.weight.detach()[c], snap[c]))
        # bias 必须精确清零：新通道不该带着旧偏移继续输出。
        self.assertEqual(float(conv.bias[0]), 0.0)
        self.assertEqual(float(conv.bias[3]), 0.0)
        # 其余通道的 bias 也必须原样保留，否则"只重置指定通道"这个契约就破了。
        self.assertTrue(torch.equal(conv.bias.detach()[[i for i in range(8) if i not in (0, 3)]],
                                    bias_snap[[i for i in range(8) if i not in (0, 3)]]))

    def test_reset_out_of_range(self):
        """通道号越界（99 vs 只有 8 个通道）必须抛 ValueError。

        WHY 这是本文件最该有的一条防御性用例：通道号来自诊断报告 + 处方拼接，
        属于"LLM 可能写错"的输入。若不检查，Python 的负索引会从尾部绕回，
        通道 99 则会直接 IndexError 或者更糟 —— 静默改错张量。
        reset.py 的注释把这条列为必须显式检查的理由，这里就是它的回归测试。
        """
        with self.assertRaises(ValueError):
            reset_channels(nn.Sequential(nn.Conv2d(4, 8, 3)), "0", [99])

    def test_reset_rejects_non_conv(self):
        """把 LayerNorm 当卷积传进来必须抛 ValueError，而不是静默改错对象。

        WHY 要专门测类型：模块名同样来自处方/诊断字符串。ops/registry 的
        ReLU→卷积映射一旦哪天返回了非卷积模块，这里必须立刻炸掉 ——
        否则 `w.shape[1]`（按 Conv2d 的 4 维解释）会在一维权重上以 IndexError 的
        形式炸在函数中段，或者更隐蔽地按"通道"写入形状不对的切片。
        到那时，报错点离真正的原因（映射给错了模块）已经隔了好几层调用。
        """
        with self.assertRaises(ValueError):
            reset_channels(nn.Sequential(nn.LayerNorm(8)), "0", [0])

    # ---- SVD 低秩：ratio=1 近似恒等，ratio<1 改变权重但保形状 ----
    def test_svd_full_rank_identity(self):
        """rank_ratio=1.0 是"满秩重建"，只能做到近似恒等（atol=1e-4），不要求逐位相等。

        WHY 这里必须用 allclose 而不是 torch.equal：SVD 重建走的是
        UΣVᵀ 三段矩阵乘法，即便保留全部奇异方向，浮点舍入也必然带来微小偏差。
        lowrank.py 的模块注释专门把这条列成"容易忽略的细节"——
        如果有人"顺手"把断言改成 equal，这条测试会以看似随机的形式崩掉。
        WHY 阈值取 1e-4 而不是更松：重建误差应当落在浮点噪声量级；
        放宽到 1e-2 就分不清"浮点误差"与"真的少保留了秩方向"了。
        """
        m = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1))
        snap = m[0].weight.detach().clone()
        svd_lowrank(m, "0*", 1.0)
        self.assertTrue(torch.allclose(m[0].weight.detach(), snap, atol=1e-4))

    def test_svd_lowrank_changes(self):
        """rank_ratio=0.25 必须真的改变权重，同时**形状不变**（低秩是近似，不是降维）。

        WHY 同时断言形状与"变了"：这两条是低秩原语的一对反直觉性质。
        低秩近似把权重压到 rank≈min(shape)/4，但参数张量的形状必须原封不动
        （否则下游 conv 的通道数就对不上，模型直接崩）；反过来，
        如果只保留形状而权重没变，说明 SVD 根本没有生效（比如 rank 被算成了满秩）。
        两条都断言，才能同时堵住"没生效"和"改了结构"这两个方向的失效。
        """
        m = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1))
        snap = m[0].weight.detach().clone()
        svd_lowrank(m, "0*", 0.25)
        self.assertEqual(tuple(m[0].weight.shape), tuple(snap.shape))
        # 这里用 assertFalse(allclose) 即可：要证明的是"确实变了"，
        # 变多少由 rank_ratio 决定，不是本用例的断言对象。
        self.assertFalse(torch.allclose(m[0].weight.detach(), snap))

    # ---- 选择性解冻：解冻清单与 requires_grad 状态 ----
    def test_selective_unfreeze(self):
        """'mid*' 解冻后，必须**只有** mid 块可训练，且返回的解冻清单与状态一致。

        WHY 要断言全模型的 requires_grad（而不是只看 unfrozen 列表）：
        返回值是"打算解冻谁"，requires_grad 才是"实际谁会被训练"。
        两者不一致正是本项目最严重的那类 bug —— 报告里写着"只调 mid"，
        实际却在训全模型，结论直接作废。所以这里逐个参数对账。
        WHY 还要测 unfreeze_all：它是闭环每轮结束与异常退出时的兜底。
        没有它，一次失败的康复会让模型永久停在全冻结状态，下一轮
        "全量微调臂"就会静默地什么都不学 —— 这种 bug 从日志里几乎看不出来。
        """
        r = selective_unfreeze(self.model, "mid*", 1e-3)
        self.assertTrue(all(n.startswith("mid") for n in r["unfrozen"]))
        # 非空：若 pattern 一个都没命中，unfreeze_patterns 会抛错；能走到这里
        # 说明确实有参数被解冻，"空清单也算通过"的假绿必须排除。
        self.assertGreater(len(r["unfrozen"]), 0)
        for n, p in self.model.named_parameters():
            self.assertEqual(p.requires_grad, n.startswith("mid"))
        unfreeze_all(self.model)
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))

    def test_selective_unfreeze_bad_pattern(self):
        """pattern 匹配不到参数时必须抛 ValueError，并且**先把模型恢复成全可训练**。

        WHY 后半句才是重点：`unfreeze_patterns` 的第一步是"全部冻结"，
        如果匹配失败就裸抛异常，模型会停在全冻结状态被返回给调用方。
        闭环捕获异常后继续下一轮，于是后续所有训练都静默地不更新任何参数。
        所以"失败兜底"必须和"失败报错"一起断言 —— 只测抛错的话，
        兜底那行代码删掉了测试也不会红。
        """
        with self.assertRaises(ValueError):
            selective_unfreeze(self.model, "nonexistent*", 1e-3)
        # 兜底：失败后应恢复全可训练
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))

    def test_unfreeze_patterns_union(self):
        """多 pattern 解冻取**并集**：'mid*' 与 'dec1*' 都必须被放开，其余仍冻结。

        WHY 用 startswith(("mid", "dec1")) 对账全模型：
        并集语义最容易写错成"只保留最后一个 pattern 命中"（循环里覆盖而不是累加），
        那种 bug 下 unfrozen 列表非空、单看返回值得不出问题，只有逐参数对账才抓得住。
        WHY 还要测 bad case 的兜底：多 pattern 版本同样有"全冻结后抛错"的陷阱，
        而且它比单 pattern 版更容易踩到（只要有一个 pattern 拼错就整批失败）。
        """
        from neurosurg.ops.unfreeze import unfreeze_patterns
        info = unfreeze_patterns(self.model, ["mid*", "dec1*"], 5e-5)
        self.assertGreater(len(info["unfrozen"]), 0)
        for n, p in self.model.named_parameters():
            self.assertEqual(p.requires_grad, n.startswith(("mid", "dec1")))
        with self.assertRaises(ValueError):
            unfreeze_patterns(self.model, ["nope*"], 1e-4)
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))

    # ---- ReLU -> conv 归属 ----
    def test_owner_conv_of_relu(self):
        """'enc1.2'（ReLU）必须映射回 'enc1.0'（产生这路激活的卷积）。

        WHY 需要这个映射：诊断报告里的死通道是按 **ReLU 输出**统计的，
        而真正要重初始化的是**卷积核**的 out_channels —— 通道维度只存在于卷积上。
        映射错了会去改一个形状不对的张量，或者在错误的位置"修好了"一个假问题。
        这条断言（enc1.2 → enc1.0）实际上是在钉死 conv_block 的子模块顺序约定：
        index 0 是 Conv、index 2 是 ReLU。改动那个顺序，这里会立刻失败。
        """
        conv_name, conv = owner_conv_of_relu(self.model, "enc1.2")
        self.assertEqual(conv_name, "enc1.0")
        # 还要求返回的真的是卷积对象：调用方会直接拿它取 weight 做重初始化。
        self.assertIsInstance(conv, nn.Conv2d)

    # ---- 处方执行入口 ----
    def test_apply_prescription(self):
        """走完整执行入口：两条操作都执行、都进报告，且改动范围与 pattern 完全吻合。

        WHY 要测"入口"而不只是各原语：闭环真正调用的就是 `apply_prescription`，
        它负责校验 → 分派 → 把 touched/rehab 附进报告。原语各自再正确，
        分派表写错（例如把 weight_scale 派给 gn_gain_rescale）也全盘皆错，
        而这种错误只有在这个层级才看得见。
        WHY 断言 `len(report["operations"]) == 2`：报告条数必须等于处方条数。
        下游是按报告逐条登记 touched / rehab 的，少一条就意味着某处静默吞了操作，
        审计时会看到"处方写了两条、只执行了一条"却没有任何异常记录。
        WHY 混合"改数值"与"改 requires_grad"两类操作：缩放只动数值、
        解冻只动梯度开关，两者互不干扰 —— 这条用例顺带证明分派顺序不会让它们互相污染。
        """
        snap = snapshot(self.model)
        rx = {"round": 1, "operations": [
            {"op": "weight_scale", "pattern": "mid*", "scale": 1.5},
            {"op": "selective_unfreeze", "pattern": "mid*", "lr": 1e-3},
        ]}
        report = apply_prescription(self.model, rx)
        self.assertEqual(len(report["operations"]), 2)
        for n, p in self.model.named_parameters():
            if n.startswith("mid"):
                # weight_scale 按参数名匹配，所以 mid 块的卷积核、GN 增益
                # （以及若有 bias）都会一起被乘 1.5；解冻不改数值，故仍可逐一比对。
                self.assertTrue(torch.allclose(p.detach(), snap[n] * 1.5))
            else:
                self.assertTrue(torch.equal(p.detach(), snap[n]), f"{n} 不应被改动")
        # 收尾：本用例把模型留在了"只解冻 mid"的状态，显式恢复全可训练。
        # 虽然 setUp 会重建模型，但让用例不把全局状态带出去是更稳妥的习惯。
        unfreeze_all(self.model)

    def test_apply_prescription_invalid(self):
        """非法处方必须在**动刀之前**就被挡下，且抛的是 PrescriptionError。

        WHY 两条非法用例要同时存在：
          · `no_such_op` 测"名字维度"——医生不能发明原语；
          · `scale=99.0` 测"数值维度"——原语本身只拒绝 scale<=0，
            99.0 它照改不误，能挡住它的只有 Schema 的范围检查。
        WHY 断言 PrescriptionError 而不是宽泛的 ValueError：
        该异常继承自 ValueError，由 `assert_valid` 抛出。
        断言具体类型等价于断言"错误发生在校验层，而不是执行层"——
        如果哪天校验被挪到执行之后，模型已经被改了一半才报错，这里会立刻红。
        """
        with self.assertRaises(PrescriptionError):
            apply_prescription(self.model, {"round": 1, "operations": [
                {"op": "no_such_op", "pattern": "*"}]})
        with self.assertRaises(PrescriptionError):
            apply_prescription(self.model, {"round": 1, "operations": [
                {"op": "weight_scale", "pattern": "mid*", "scale": 99.0}]})

    def test_apply_prescription_skips_unmatched_op(self):
        """匹配不到目标的单条操作记为 skipped 并继续，**不能中断整轮**。

        WHY 这是执行层刻意的容错设计：一轮手术里有多个操作，
        不能因为其中一个 pattern 写错，就把前面已经生效的部分连同报告一起丢掉
        （回滚由门控兜底，但报告必须完整，否则审计时说不清到底发生了什么）。
        这里用 `enc1.2` 触发失败：它是 ReLU 模块名，而 gn_gain_rescale
        只认 GroupNorm/LayerNorm，于是原语抛 ValueError 被记成 skipped。
        WHY 还要断言第二条操作仍在报告里（且 op 名正确）：
        这一句才是"跳过后继续"的证据。若 try/except 被去掉，
        模型会停在"只做了一半手术"的状态，而且报告里连痕迹都没有。
        """
        rx = {"round": 2, "operations": [
            {"op": "gn_gain_rescale", "pattern": "enc1.2", "scale": 0.9},  # ReLU 级 pattern 匹配不到 GN
            {"op": "weight_scale", "pattern": "enc*", "scale": 1.2},
        ]}
        report = apply_prescription(self.model, rx)
        # 失败必须"可见"：带 skipped 标记 + 原始错误原因，方便复盘是哪条处方写错了。
        self.assertTrue(report["operations"][0].get("skipped"))
        self.assertIn("reason", report["operations"][0])
        # 后续操作照常执行并记录 —— 失败一条不等于废掉整轮。
        self.assertEqual(report["operations"][1]["op"], "weight_scale")

    # ---- 康复范围：只碰操作真正改到的参数 ----
    def test_names_touched_by_op(self):
        """三种操作的"真正改到谁"必须精确：GN 只报 `.1.weight`，剪枝只报 enc 的权重，重置只报卷积权重。

        WHY 这张列表是全项目最关键的一处：闭环用 `touched` 决定康复练谁。
        算宽了（例如 gn 操作返回整块），"只调增益"的轻量编辑就偷偷变成全量微调，
        实验结论随之作废 —— `ops/registry.py` 的模块注释里记着这件事的来龙去脉。
        所以这里逐个操作对"名字形状"下断言，而不只是断言非空。
        WHY 两个 `all(...)` 带上原始列表作为失败信息：断言失败时要能直接看到
        到底是哪个名字混进来了（`self.assertTrue(x, gn)` 的第二个参数就是它）。
        WHY reset_dead_units 期望恰好是 ["mid.0.weight"]：这个操作按通道重置，
        但参数粒度只有整张权重张量，所以报告的是那个卷积（块内 index 0）。
        """
        from neurosurg.ops.registry import names_touched_by_op
        gn = names_touched_by_op(self.model, {"op": "gn_gain_rescale", "pattern": "*"})
        self.assertTrue(gn)
        # '.1.weight' 是 conv_block 里 GroupNorm 的位置：gn 操作绝不许碰卷积核。
        self.assertTrue(all(n.endswith(".1.weight") for n in gn), gn)
        pr = names_touched_by_op(self.model, {"op": "magnitude_prune", "pattern": "enc*"})
        self.assertTrue(pr)
        # 剪枝只动 dim>=2 的参数：名字必须以 '.weight' 结尾，且落在 enc 块内。
        self.assertTrue(all(n.startswith("enc") and n.endswith(".weight") for n in pr))
        rs = names_touched_by_op(self.model, {"op": "reset_dead_units", "pattern": "mid*"})
        # 用 assertEqual 而非 assertIn：多报一个参数就说明范围又泄漏了。
        self.assertEqual(rs, ["mid.0.weight"])

    def test_unfreeze_names(self):
        """按参数名解冻必须**恰好**是给定的那两个，多一个少一个都不行。

        WHY 用 assertEqual(got, set(names)) 而不是 issubset：
        这里要同时防两个方向 —— "该解冻的没解冻"（训练不生效）与
        "多解冻了别的"（康复范围泄漏）。用子集断言只能防前一个方向，
        而后一个方向正是本项目踩过的坑。
        WHY 与 pattern 版并存：pattern 会因通配符过宽顺带解冻整块，
        names 版是"康复阶段的主力入口"，它才是范围可控的真正保证。
        WHY 名字写错要报错：否则会"解冻了个寂寞"，训练照跑、参数不动，
        从日志上完全看不出异常。
        """
        from neurosurg.ops.unfreeze import unfreeze_names
        names = ["mid.0.weight", "dec1.0.weight"]
        unfreeze_names(self.model, names, 1e-4)
        got = {n for n, p in self.model.named_parameters() if p.requires_grad}
        self.assertEqual(got, set(names))
        with self.assertRaises(ValueError):
            unfreeze_names(self.model, ["no_such_param.weight"], 1e-4)
        # 收尾恢复：本用例故意留下"只解冻两个参数"的状态，显式清干净。
        unfreeze_all(self.model)

    def test_rehab_scope_is_light_for_gn(self):
        """只做增益调整时，康复训练的参数必须远少于全模型（防止退化成全量微调）。

        WHY 这条断言的是"体量级"而不是"具体名单"：`touched` 就是闭环拿去
        定康复范围的基准，只要它保持在 5% 以下，轻量编辑就不可能退化成全量微调。
        历史上那个 bug 的形态正是"gn 操作把整块参数都报进 touched"——
        在 base=8 下，光 mid 一个块就占全模型三成以上，5% 的红线会瞬间报警。
        WHY 阈值取 5% 而不是更紧：GN 占比随 base 与层数浮动，
        留一点余量避免脆性；但 5% 与"整块"（几十个百分点）之间差着一个数量级，
        判别力完全够用。
        """
        rx = {"round": 1, "operations": [{"op": "gn_gain_rescale", "pattern": "*",
                                         "scale": 1.05, "finetune_steps": 10}]}
        report = apply_prescription(self.model, rx)
        # 把所有操作的 touched 摊平：这才是康复阶段真正允许训练的参数集合。
        touched = [n for op in report["operations"] for n in op.get("touched", [])]
        total = sum(p.numel() for p in self.model.parameters())
        light = sum(dict(self.model.named_parameters())[n].numel() for n in touched)
        self.assertLess(light, total * 0.05, f"增益调整只应碰极少量参数：{light}/{total}")


if __name__ == "__main__":
    unittest.main()
