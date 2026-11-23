"""neurosurg.ops：手术操作库（封闭原语集）。

LLM/随机医生只能从这些原语中"选操作 + 填参数"，不生成任意代码——
保证每次手术可确定性重放、可单元测试、可审计。
"""

from .surgery import apply_prescription

__all__ = ["apply_prescription"]
