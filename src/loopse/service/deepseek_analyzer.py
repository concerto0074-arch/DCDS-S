"""DeepSeekAnalyzer — optional AI interpretation for LoopSE reports."""

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Dict, Optional

logger = logging.getLogger("loopse")


class DeepSeekAnalyzer:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        self.model = model or os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def analyze(self, *, metrics: Dict, config: Optional[Dict] = None, timeout: int = 45) -> Optional[str]:
        if not self.available:
            return None

        summary = metrics.get("summary", {}) if isinstance(metrics, dict) else {}
        evaluation = metrics.get("evaluation") if isinstance(metrics, dict) else None
        prompt_payload = {
            "summary": summary,
            "evaluation": evaluation,
            "multi_tolerance": metrics.get("multi_tolerance") if isinstance(metrics, dict) else None,
            "hiccups_compatible_diagnostic": metrics.get("hiccups_compatible_diagnostic") if isinstance(metrics, dict) else None,
            "config": config or {},
        }
        prompt = (
            "你是 LoopSE 平台的三维基因组 Hi-C 结构变异与染色质 loop 分析专家，"
            "需要为科研用户生成一段可直接嵌入 HTML 报告的中文智能解读。\n\n"
            "【输入说明】\n"
            "下方 JSON 来自一次 LoopSE pipeline 运行，可能包含 summary、evaluation、multi_tolerance、"
            "hiccups_compatible_diagnostic 和 config。你只能基于 JSON 中实际存在的字段进行分析。\n\n"
            "【硬性约束】\n"
            "1. 禁止编造不存在的样本来源、细胞系、实验批次、测序平台、GT 文件或指标。\n"
            "2. 禁止把 evidence_tier/evidence_profile 当作过滤规则；必须说明它是 baseline-preserving 的解释/排序增强，"
            "不会改变 loop 坐标、数量、FDR、NMS 或 benchmark。\n"
            "3. 如果没有 gold standard 或 evaluation 为空，必须明确说明无法进行 GT/HiCCUPS 定量验证。\n"
            "4. 如果 APA P2LL、APA Z-score、F1、in-range F1 偏低或缺失，必须采用保守措辞，建议结合图像和人工复核。\n"
            "5. 所有数值必须来自 JSON；不确定时使用“未提供”“无法判断”“建议进一步验证”。\n"
            "6. 输出不要使用 Markdown 表格，不要输出代码块，不要输出 JSON。\n\n"
            "【建议输出结构】\n"
            "请按以下 5 个小节输出，每节 1 个短段落，可使用中文小标题：\n"
            "1. 结果概述：概括染色体/分辨率/loop 数/TAD 数/运行配置中可见的关键信息。\n"
            "2. 结构信号与 APA 可信度：解释 APA P2LL、Z-score、tensor fit 或相关指标对 loop 富集可信度的意义。\n"
            "3. Evidence Profile 解读：解释 high/medium/low evidence 和 median score 的意义，并强调不能据此自动删除 low evidence loops。\n"
            "4. 与金标准/HiCCUPS 对比：如果有 evaluation，解读 precision/recall/F1/in-range F1/TP/FP/FN；如果没有，说明缺少 GT 限制。\n"
            "5. 风险提示与下一步建议：给出可执行建议，如检查 APA 图、局部 evidence 图、调整阈值、补充 GT、复核重点 loop。\n\n"
            "【语气要求】\n"
            "科研报告风格，严谨、具体、保守；不要夸大结果，不要营销化表达；总长度控制在 600-1000 中文字。\n\n"
            f"LoopSE JSON:\n{json.dumps(prompt_payload, ensure_ascii=False, default=str)}"
        )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "你是严谨的三维基因组 Hi-C / chromatin loop 生物信息学报告分析助手。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1800,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
            logger.warning("DeepSeek analysis unavailable: %s", exc)
            return None
