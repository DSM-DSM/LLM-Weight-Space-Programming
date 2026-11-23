"""处方 Schema 校验测试。

被测对象与它在系统里的位置
--------------------------
`neurosurg.schema.validate_prescription` 是闭环唯一的"入口闸门"：LLM / 规则医生 /
随机采样器写出的处方，必须先过它，才能进 `ops.surgery.apply_prescription` 动参数。
所以本文件不是"顺手补点覆盖率"，而是在给整个闭环的**信任边界**写回归测试 ——
下面每个用例都对应一类真实会出现的坏处方（越界、拼写错误、类型混淆、注入串）。

为什么大部分断言是"错误列表非空"，而不是 assertRaises
------------------------------------------------------
`validate_prescription` 的契约是**返回全部错误**（错误原文要回传给 LLM 让它自己改），
只有外层 `assert_valid` 才把错误列表转成 `PrescriptionError`。
两层混着测就分不清"校验没抓到"和"抓到了但没抛"，所以本文件按入口分成两组：
多数用例测"收集式"那一层，最后一例专测"抛异常式"那一层。

一个必须守住的前提
------------------
每个反例都重新调用 `valid_rx()` 拿一份**新的** dict，而不是共享一个对象。
否则某条用例把 `sparsity` 改成 0.95 之后，后面的用例就都建立在"已经坏掉"的
基准上，失败堆叠在一起，根因反而读不出来。
"""

import unittest

from neurosurg.schema import PrescriptionError, assert_valid, validate_prescription


def valid_rx():
    """构造一条"最小但合法"的处方，作为所有反例用例的基准。

    WHY 固定成"一个剪枝 + 一个死通道重置"这两个操作：
      · 剪枝只有 required 字段（pattern / sparsity），走的是最简单的路径；
      · reset_dead_units 同时带 optional 字段（max_channels）与更窄的 eps 范围，
        走的是 required + optional + ranges 三条校验路径。
    两者合起来刚好覆盖 Schema 的全部分支。只要基准本身合法（由 `test_valid` 兜住），
    后续每条用例"只改一个字段"就等价于单变量对照 —— 报出的错误必然由那一处改动引起。

    WHY 每次调用都返回新对象（而不是模块级单例）：dict 是可变的，
    用例之间共用一份就会被前一条用例的改动污染（见模块 docstring 最后一段）。
    """
    return {"round": 1, "operations": [
        {"op": "magnitude_prune", "pattern": "enc*", "sparsity": 0.2},
        {"op": "reset_dead_units", "pattern": "enc*", "eps": 1e-4, "max_channels": 64},
    ]}


class TestSchema(unittest.TestCase):
    """把 Schema 的规格写成可执行文档：先证明"对的能过"，再逐条证明"错的会被拦住"。

    用例顺序刻意从"应该通过"排到"应该拒绝"，读下来就是这份 Schema 的说明书；
    每条用例都在注释里点明它防的是哪一类 bug，方便日后改 Schema 时判断"这条还能不能删"。
    """

    def test_valid(self):
        """合法处方必须两条入口都放行：一条返回空错误列表，一条不抛异常。

        WHY 要同时断言两个入口：`validate_prescription`（收集式，给 LLM 回传用）与
        `assert_valid`（抛异常式，给执行层当闸门用）是两个并列契约的实现。
        只测其中一个，另一边"永远返回空 / 永远不抛"这种失效就完全测不出来 ——
        而这恰好是最可怕的一类失效：闸门形同虚设，后面全是脏数据。
        """
        # 空列表是"合法"的唯一表示；断言 == [] 而不是 assertFalse，
        # 是为了让失败信息里直接打印出错误原文，省一次复现。
        self.assertEqual(validate_prescription(valid_rx()), [])
        # 第二个入口只要"不抛"即合格（assert_valid 的返回值为 None，没有可断言的量）。
        assert_valid(valid_rx())  # 不抛异常

    def test_not_dict(self):
        """顶层不是 JSON 对象时必须返回错误，而不是抛 TypeError 把闭环打崩。

        WHY 用字符串 "not a dict" 而不是 None：LLM 最常见的事故是"把处方当自然语言
        段落返回"—— 也就是一个 str（有时还裹着 markdown 代码块围栏）。
        这种输入一进 `rx.get("operations")` 就是 AttributeError。
        校验器必须在访问任何字段之前先判类型，本用例就是那条"提前返回"分支的守门人。
        """
        self.assertTrue(validate_prescription("not a dict"))

    def test_missing_round(self):
        """缺少 round 必须报错：它是日志对齐的主键，缺了整轮实验就对不上号。

        WHY 用 del 删字段而不是手写一个没有 round 的字面量：del 保证其余字段与基准
        逐字一致，错误只能来自"少了一个必需字段"，排除了其他干扰变量。
        另外注意 round 缺失**不会短路**，operations 依旧会被逐条检查 ——
        这正是"一次把错误给全"的设计意图（LLM 才能一轮改完，而不是改一个报一个）。
        """
        rx = valid_rx()
        del rx["round"]
        self.assertTrue(validate_prescription(rx))

    def test_unknown_op(self):
        """不在 OP_SPECS 里的操作名必须被拒绝，并且错误文本要点名它。

        WHY 要断言 "brain_transplant" 出现在错误信息里：闭环会把错误**原文**回传
        给 LLM 要求重写。如果只报"操作非法"却不说是哪一个，模型下一轮只能靠猜，
        容易反复踩同一个坑。所以这条断言实质上在测"错误信息的可用性"，
        而不只是"拒绝了"—— 错误文案也是接口的一部分。
        """
        rx = valid_rx()
        rx["operations"][0]["op"] = "brain_transplant"
        errs = validate_prescription(rx)
        self.assertTrue(any("brain_transplant" in e for e in errs))

    def test_out_of_range(self):
        """数值字段的上界与下界都必须拦住：0.95 与 -0.1 都要报错。

        WHY 两端都测：sparsity 的区间是左闭右开 [0, 0.9)（见 schema.OP_SPECS），
        `_check_number` 用四元组控制开闭。只测上界的话，"0.9 究竟该不该放行"
        这条开闭逻辑写反了也不会被发现 —— 而 sparsity=1.0 的语义正是
        "把整层权重清零"的自杀式处方，它必须被挡在外面。
        WHY 同一个 dict 连改两次是安全的：前一条断言若失败会立刻中止用例，
        后一行根本不会执行，不存在"踩在坏值上继续改"的污染问题。
        """
        rx = valid_rx()
        rx["operations"][0]["sparsity"] = 0.95  # 上限 0.9
        self.assertTrue(validate_prescription(rx))
        rx["operations"][0]["sparsity"] = -0.1
        self.assertTrue(validate_prescription(rx))

    def test_unknown_field(self):
        """未知字段必须报错，并且错误文本里要出现那个字段名。

        WHY 这条是整个 Schema 最有价值的一条：字段名拼错（sparsiy / secret_knob）
        如果被静默忽略，处方会"看着执行成功、其实一步没做"。这类 bug 不会在
        执行报告里留下任何痕迹，只会体现在最终指标上，归因成本极高。
        schema.py 的模块注释把"未知字段直接报错"列为三条硬约定之一，
        这里就是那条约定的回归测试 —— 顺手也守住了"医生不能私自加旋钮"。
        """
        rx = valid_rx()
        rx["operations"][0]["secret_knob"] = 1
        self.assertTrue(any("secret_knob" in e for e in validate_prescription(rx)))

    def test_bad_pattern_chars(self):
        """pattern 只接受通配字符白名单，含空格/分号的自由文本必须被拒绝。

        WHY 故意写成 "bad pattern; rm -rf" 这种带 shell 语气的串：pattern 会进日志、
        进 JSONL、还会被摘要进提示词，任何"自由文本"都有被下游当成指令的风险。
        校验器用的是 `re.fullmatch` 白名单（字母数字 . _ * ? [ ] -），
        因此这里验证的是"白名单起作用"，而不是"恰好挡住了 rm -rf"——
        以后想加字符（比如加逗号）时会立刻被这条用例提醒。
        """
        rx = valid_rx()
        rx["operations"][0]["pattern"] = "bad pattern; rm -rf"
        self.assertTrue(any("pattern" in e for e in validate_prescription(rx)))

    def test_bool_not_int(self):
        """`steps=True` 必须按类型错误拒绝，绝不能被当成整数 1 放行。

        WHY 这是 Python 特有的坑：`isinstance(True, int)` 为 True。
        只写 `isinstance(val, int)` 的校验器会让 True 静默通过，随后某处拿 steps
        当步数用，于是出现一个"只微调 1 步"的诡异实验臂 —— 数字看着正常，
        口径已经跑偏，且很难从日志看出来。schema.py 的 int 与 float 两个分支都
        显式排除了 bool，本用例就是那两个分支的回归测试。
        """
        rx = {"round": 1, "operations": [
            {"op": "selective_unfreeze", "pattern": "mid*", "lr": 1e-3, "steps": True}]}
        self.assertTrue(any("steps" in e for e in validate_prescription(rx)))

    def test_empty_operations(self):
        """空 operations 必须被拒绝：一轮"什么都不做"的处方不算合格处方。

        WHY 单独测这一条：`operations: []` 结构上完全合法（确实是个 list），
        只是语义上没有意义。若不拦，闭环会空跑一轮手术、白扣一轮康复预算，
        最终表现为"某些臂莫名其妙毫无变化"，而日志里一切正常。
        """
        self.assertTrue(validate_prescription({"round": 1, "operations": []}))

    def test_assert_valid_raises(self):
        """assert_valid 是执行层的硬闸门：非法处方必须抛 PrescriptionError。

        WHY 断言具体类型而不写 Exception：`PrescriptionError` 继承自 ValueError，
        闭环靠这个类型区分两件事 —— "处方不合法、该退回让医生重写" 与
        "执行期真出错了、该记失败并跳过"。若放宽成 Exception，
        某天异常类型被改成 RuntimeError，闭环的这层分流会静默失效，
        而本条测试依然全绿。
        """
        with self.assertRaises(PrescriptionError):
            assert_valid({"round": 1, "operations": []})


if __name__ == "__main__":
    unittest.main()
