"""neurosurg.doctor：外科医生（处方生成器）。"""

from . import deepseek_doctor, random_doctor, rule_doctor  # noqa: F401

__all__ = ["deepseek_doctor", "random_doctor", "rule_doctor"]
