"""DeepSeek 外科医生：读诊断报告 → 在封闭操作库内开结构化处方（本方法 Ours）。

设计约束（每一条都是为了"可复现、可审计"）
------------------------------------------
- **纯标准库**：只用 urllib，不引第三方 SDK（避免版本漂移导致提示词或参数悄悄变化）；
- **密钥不入库**：从 `DEEPSEEK_API_KEY` 读，`.env.local` 已在 .gitignore；
- **只输出 JSON**：模型不能生成代码、不能发明操作；返回的处方必须过 `neurosurg.schema` 校验，
  不合法时把**错误原文**回传让它自己改（最多重试一次）；
- **成本可见**：返回 `(处方, usage)`，token 用量由闭环写进 JSONL，可用于算"每提升一点 SSIM 的 API 开销"。

两版提示词
----------
`SYSTEM_PROMPT`（默认，v2）：要求"每轮最多 2 个操作、必须指向同一个块"，
    对应实验里的 A5「克制提示词」消融。
`SYSTEM_PROMPT_V1`（历史版本）：只要求"1~3 个操作"，复现早期实验时用。
两版都在文件里保留，方便对照"提示词松紧"对处方质量的影响。
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from ..env import load_local_env
from ..schema import OP_SPECS, assert_valid, ops_summary_for_prompt, validate_prescription

API_URL = "https://api.deepseek.com/chat/completions"

SYSTEM_PROMPT = """你是一位专精神经网络"神经外科手术"的医生。你的病人是一个小型视频预测 U-Net（块命名：stem/enc1/enc2/mid/dec1/dec2/head；conv_block = Conv2d+GroupNorm+ReLU，因此 pattern 如 'enc*' 匹配整块、'mid.1' 匹配 GroupNorm）。

你只能从以下封闭操作库中选择操作并填参数，不能发明新操作、不能生成代码：
{ops}

处方格式（严格 JSON，不要输出任何其他文字）：
{{"round": <int>, "operations": [{{"op": "...", ...参数...}}], "rationale": "<一句话依据诊断的判断>", "budget_note": "<一句话预算说明>"}}

决策要求：
1. 先看诊断报告里哪些层"病了"（死通道多、增益漂移、梯度异常、奇异值塌缩），对最重的部位下刀；
2. **手术要克制**：每轮最多 2 个操作，且这些操作的 pattern 必须指向**同一个块**（例如都用 'dec1*'）；
3. 破坏性操作（reset_dead_units / magnitude_prune / svd_lowrank / weight_scale / gn_gain_rescale）必须带 finetune_steps 作为"康复预算"（0~2000）；
4. **康复范围越宽越接近全量微调，越没有"手术"价值**；只动一个块、少量通道的手术才划算；
5. pattern 用块级通配（如 'enc2*'、'mid*'）除非有明确证据指向子模块。"""

# v1 提示词（历史版本，保留以便复现早期实验）
SYSTEM_PROMPT_V1 = """你是一位专精神经网络"神经外科手术"的医生。你的病人是一个小型视频预测 U-Net（块命名：stem/enc1/enc2/mid/dec1/dec2/head；conv_block = Conv2d+GroupNorm+ReLU，因此 pattern 如 'enc*' 匹配整块、'mid.1' 匹配 GroupNorm）。

你只能从以下封闭操作库中选择操作并填参数，不能发明新操作、不能生成代码：
{ops}

处方格式（严格 JSON，不要输出任何其他文字）：
{{"round": <int>, "operations": [{{"op": "...", ...参数...}}], "rationale": "<一句话依据诊断的判断>", "budget_note": "<一句话预算说明>"}}

决策要求：
1. 先看诊断报告里哪些层"病了"（死通道多、增益漂移、梯度异常、奇异值塌缩），对最重的部位下刀；
2. 每轮处方克制（1~3 个操作），不要一次动全身；
3. **破坏性操作（reset_dead_units / magnitude_prune / svd_lowrank / weight_scale / gn_gain_rescale）必须带 finetune_steps 作为"康复预算"**（0~2000），闭环会按你给的范围做局部康复微调；没有康复的动作大概率让指标变差，切勿省略；
4. pattern 用块级通配（如 'enc2*'、'mid*'）除非有明确证据指向子模块。"""


def _chat(messages: list[dict], api_key: str, model: str, temperature: float = 0.2,
          retries: int = 3) -> tuple[str, dict]:
    """调用 chat/completions，返回 (content, usage)；网络错误带退避重试。

    几个刻意的选择：
      - `temperature=0.2`：处方需要稳定，不需要"发挥"；
      - `timeout=120`：DeepSeek 在长提示词下偶尔超过 60 秒，太短会误判为失败；
      - 退避 2s / 5s：只对**网络类**错误重试（URLError/Timeout/Connection），
        4xx（例如 key 错）会立刻抛出来，不会无意义地重试三次；
      - `max_tokens=2000`：处方很小，给太多反而让模型啰嗦。
    """
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 2000,
    }).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(API_URL, data=body, headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            return out["choices"][0]["message"]["content"], out.get("usage", {})
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 + 3 * attempt)  # 2s / 5s 退避

    raise RuntimeError(f"DeepSeek 接口连续 {retries} 次不可达：{last_err}") from last_err


def _extract_json(text: str) -> dict:
    """从模型输出中抽取 JSON（容忍 markdown 代码围栏与前后废话）。

    做法：先去掉 ```json 围栏，再取第一个 `{` 到最后一个 `}` 的切片。
    不追求"完美解析"，只保证：合法 JSON 一定能抽出来，非法内容一定报错。
    """
    text = re.sub(r"```(?:json)?", "", text).strip()
    lo, hi = text.find("{"), text.rfind("}")
    if lo < 0 or hi <= lo:
        raise ValueError("模型输出中未找到 JSON 对象")
    return json.loads(text[lo:hi + 1])


def prescribe(report: dict, history: list[dict], round_idx: int,
              api_key: str | None = None, model: str | None = None,
              prompt_style: str = "v2", budget_info: dict | None = None) -> tuple[dict, dict]:
    """生成一条处方。history 是此前各轮 {处方, 指标} 的简短摘要。

    参数：
        report:      诊断报告（已被闭环压到 5 位小数）
        history:     历史轮次摘要，只取最近 3 轮（控制提示词长度）
        round_idx:   当前轮次；**以编排层为准**，模型自己数的轮次会被覆盖
        prompt_style:'v2'（默认，含手术克制约束）或 'v1'（早期版本，仅供复现）
        budget_info: {'budget_left', 'steps_per_round'}，让医生有预算感

    返回 (处方 dict, token 用量 dict)。

    提示词的拼装顺序是固定的：系统提示（角色+操作库+格式）→ 诊断 JSON →
    历史 3 轮 → 预算 → "请开处方"。保持顺序不变，才能让不同实验之间的差异只来自
    内容（有没有诊断、提示词哪一版），而不是来自模板漂移。
    """
    load_local_env()
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
    if not api_key:
        raise RuntimeError("缺少环境变量 DEEPSEEK_API_KEY（外科医生无法上班）")

    # 选提示词模板：v1 是历史版本，其余一律用默认（v2）
    template = SYSTEM_PROMPT_V1 if str(prompt_style).lower() == "v1" else SYSTEM_PROMPT

    # 操作库规格由 schema 渲染进提示词 —— 单一事实来源，改 Schema 自动改提示词
    sys_prompt = template.format(ops=ops_summary_for_prompt())

    diag = json.dumps(report, ensure_ascii=False)
    hist = json.dumps(history[-3:], ensure_ascii=False) if history else "（首轮，无历史）"

    budget_txt = ""
    if budget_info:
        budget_txt = (f"\n\n### 预算\n总剩余步数 {budget_info.get('budget_left')}，"
                      f"本轮最多可用 {budget_info.get('steps_per_round')} 步康复。")

    user = (f"## 第 {round_idx} 轮\n\n### 诊断报告（JSON）\n{diag}\n\n"
            f"### 历史处方与术后指标（最近 3 轮）\n{hist}{budget_txt}\n\n请开出本轮处方。")
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
    ]

    total_usage: dict = {}
    for attempt in range(2):  # 非法时带错误反馈重试一次
        content, usage = _chat(messages, api_key, model)

        # 累加 token 用量：只累加标量；嵌套明细（如 prompt_tokens_details）保留最后一次
        for k, v in usage.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                total_usage[k] = total_usage.get(k, 0) + v
            else:  # 嵌套明细（如 prompt_tokens_details）原样保留最后一次
                total_usage[k] = v

        try:
            rx = _extract_json(content)
            rx["round"] = round_idx  # 以编排层为准，防止模型数错轮次
            errors = validate_prescription(rx)
            if errors:
                raise ValueError("; ".join(errors))
            return rx, total_usage

        except (ValueError, json.JSONDecodeError) as e:
            if attempt == 0:
                # 把错误原文回传：让模型知道自己错在哪，比让它"猜"有效得多
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user",
                                 "content": f"你的上一条处方不合法：{e}。请严格按 Schema 重新输出 JSON。"})
            else:
                # 两次都不合法 → 抛出，由编排层决定是否跳过本轮
                raise RuntimeError(f"DeepSeek 处方两次未通过校验：{e}") from e

    raise RuntimeError("unreachable")


# 便于外部检查操作库规格是否泄漏到提示词以外
# （提示词里只列出规格摘要，真正的权威仍是 schema.OP_SPECS；这里做一次启动期自检）
assert set(OP_SPECS) == {"magnitude_prune", "weight_scale", "gn_gain_rescale",
                         "svd_lowrank", "reset_dead_units", "selective_unfreeze"}
