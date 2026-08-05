"""ReportGenerator — HTML 报告模板化导出

从 PipelineExecutionResult 生成自包含 HTML 报告,
嵌入指标表格、管线参数、产物链接和可视化图(base64)
"""

import base64
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from ..schema.pipeline_schema import PipelineExecutionResult

logger = logging.getLogger("loopse")

_CSS = """<style>
  :root {
    --primary: #2563eb; --primary-dark: #1d4ed8; --bg: #0f172a; --panel: #111827;
    --card: #ffffff; --soft: #f8fafc; --border: #e2e8f0; --text: #0f172a;
    --muted: #64748b; --ok: #16a34a; --warn: #d97706; --fail: #dc2626;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: radial-gradient(circle at top left, #dbeafe 0, #eef2f7 34%, #f8fafc 100%); color: var(--text); line-height: 1.6; }
  .hero { position: relative; overflow: hidden; background: linear-gradient(135deg, #020617 0%, #172554 45%, #2563eb 100%); color: white; padding: 44px 28px; }
  .hero:before { content: ""; position: absolute; inset: 0; background-image: linear-gradient(rgba(255,255,255,0.07) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.07) 1px, transparent 1px); background-size: 36px 36px; opacity: 0.35; }
  .hero .container { position: relative; z-index: 1; }
  .container { max-width: 1280px; margin: 0 auto; padding: 24px; }
  .hero .container { padding: 0; }
  h1 { font-size: 2.5rem; font-weight: 850; margin-bottom: 8px; letter-spacing: -0.04em; }
  h2 { font-size: 1.32rem; font-weight: 800; margin: 30px 0 12px; color: #0f172a; letter-spacing: -0.02em; }
  h3 { font-size: 1rem; font-weight: 700; margin-bottom: 10px; color: #1e293b; }
  .meta { color: #dbeafe; font-size: 0.95rem; }
  .hero-grid { display: grid; grid-template-columns: 1.5fr 1fr; gap: 20px; align-items: end; }
  .kicker { display: inline-flex; gap: 8px; align-items: center; padding: 6px 10px; border-radius: 999px; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.2); color: #bfdbfe; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 12px; }
  .verdict { background: rgba(255,255,255,0.13); border: 1px solid rgba(255,255,255,0.24); border-radius: 18px; padding: 20px; backdrop-filter: blur(14px); box-shadow: inset 0 1px 0 rgba(255,255,255,0.12); }
  .verdict strong { display: block; font-size: 1.05rem; margin-bottom: 6px; }
  .run-meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .run-chip { display: inline-flex; align-items: center; padding: 5px 9px; border-radius: 999px; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.2); color: #e0f2fe; font-size: 0.78rem; font-weight: 600; }
  .card { background: rgba(255,255,255,0.92); border: 1px solid rgba(226,232,240,0.9); border-radius: 18px; padding: 24px; margin-bottom: 18px; box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08); backdrop-filter: blur(10px); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; }
  .metric { padding: 16px; border-radius: 15px; background: linear-gradient(180deg, #ffffff, #f8fafc); border: 1px solid #e5e7eb; box-shadow: inset 0 1px 0 #fff; }
  .metric .value { font-size: 1.7rem; font-weight: 800; color: var(--primary); letter-spacing: -0.02em; }
  .metric .label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; margin-top: 2px; }
  .metric.ok .value { color: var(--ok); }
  .metric.warn .value { color: var(--warn); }
  .metric.fail .value { color: var(--fail); }
  .note { background: #eff6ff; border-left: 4px solid var(--primary); padding: 12px 14px; border-radius: 10px; color: #1e3a8a; margin: 12px 0; }
  .ai-card { background: linear-gradient(180deg, #f0f4ff, #ffffff); border: 1px solid #c7d2fe; padding: 32px; }
  .ai-card .ai-badge { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px; background: linear-gradient(135deg, #6366f1, #2563eb); color: #fff; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 18px; }
  .ai-card .ai-badge::before { content: "\2728"; font-size: 0.85rem; }
  .ai-card .ai-intro { background: #eff6ff; border-left: 4px solid var(--primary); padding: 14px 18px; border-radius: 10px; color: #1e3a8a; margin: 0 0 24px; font-size: 0.88rem; line-height: 1.7; }
  .ai-body { font-size: 0.92rem; line-height: 1.85; color: #1e293b; }
  .ai-body h3 { font-size: 1.05rem; font-weight: 700; color: #0f172a; margin: 28px 0 10px; padding-bottom: 8px; border-bottom: 2px solid #dbeafe; display: flex; align-items: center; gap: 8px; }
  .ai-body h3:first-child { margin-top: 0; }
  .ai-body h3::before { content: ''; display: inline-block; width: 4px; height: 18px; background: linear-gradient(180deg, #2563eb, #6366f1); border-radius: 2px; flex-shrink: 0; }
  .ai-body h2 { font-size: 1.15rem; font-weight: 800; color: #0f172a; margin: 32px 0 12px; padding-bottom: 8px; border-bottom: 2px solid #c7d2fe; }
  .ai-body p { margin: 8px 0; }
  .ai-body strong { color: #0f172a; font-weight: 700; }
  .ai-body em { color: #475569; font-style: italic; }
  .ai-body ul { margin: 8px 0 8px 20px; padding: 0; }
  .ai-body li { margin: 4px 0; padding-left: 4px; }
  .ai-body li::marker { color: #2563eb; }
  .ai-body blockquote { background: #f8fafc; border-left: 3px solid #94a3b8; padding: 10px 16px; margin: 12px 0; border-radius: 0 8px 8px 0; color: #475569; font-style: italic; }
  .ai-body code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 0.85em; color: #7c3aed; font-family: 'SF Mono', 'Fira Code', monospace; }
  .ai-body hr { border: none; height: 1px; background: #e2e8f0; margin: 20px 0; }
  .ai-footer { margin-top: 24px; padding-top: 16px; border-top: 1px solid #e2e8f0; font-size: 0.78rem; color: #94a3b8; display: flex; align-items: center; gap: 6px; }
  .ai-footer::before { content: "\u26A0\uFE0F"; }
  .two-col { display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 18px; align-items: stretch; }
  .finding-list { display: grid; gap: 10px; }
  .finding { padding: 12px 14px; border-radius: 12px; background: #f8fafc; border: 1px solid #e2e8f0; }
  .finding b { display: block; color: #0f172a; margin-bottom: 3px; }
  .pipeline { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }
  .step { position: relative; padding: 14px 12px; border-radius: 14px; background: linear-gradient(180deg, #eff6ff, #ffffff); border: 1px solid #bfdbfe; min-height: 96px; }
  .step span { display: inline-flex; width: 26px; height: 26px; align-items: center; justify-content: center; border-radius: 50%; background: #2563eb; color: #fff; font-weight: 800; font-size: 0.78rem; margin-bottom: 8px; }
  .step b { display: block; font-size: 0.86rem; }
  .step p { color: #64748b; font-size: 0.78rem; margin-top: 4px; }
  .image-grid { display: grid; grid-template-columns: 1fr; gap: 18px; }
  .image-card { background: #fff; border: 1px solid var(--border); border-radius: 18px; padding: 18px; box-shadow: 0 12px 32px rgba(15, 23, 42, 0.07); }
  .image-card.priority { border-color: #60a5fa; box-shadow: 0 18px 46px rgba(37, 99, 235, 0.14); }
  table { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
  th, td { text-align: left; padding: 8px 12px; border-bottom: 1px solid var(--border); }
  th { font-weight: 600; color: var(--muted); text-transform: uppercase; font-size: 0.75rem; letter-spacing: 0.05em; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 0.75rem; font-weight: 600; }
  .badge-ok { background: #dcfce7; color: #166534; }
  .badge-warn { background: #fef9c3; color: #854d0e; }
  .badge-fail { background: #fee2e2; color: #991b1b; }
  .img-container { text-align: center; margin: 8px 0 0; overflow: auto; background: #f8fafc; border-radius: 12px; border: 1px solid #e5e7eb; }
  .img-container img { width: 100%; max-width: 100%; border-radius: 12px; display: block; }
  details { margin-top: 16px; }
  summary { cursor: pointer; font-weight: 700; color: var(--primary-dark); }
  footer { text-align: center; color: var(--muted); font-size: 0.75rem; margin-top: 32px; padding: 16px 0; border-top: 1px solid var(--border); }
  @media (max-width: 900px) { .hero-grid, .two-col, .pipeline { grid-template-columns: 1fr; } h1 { font-size: 1.85rem; } }
  @media (max-width: 640px) { .container { padding: 12px; } h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; } .grid { grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); } .metric .value { font-size: 1.3rem; } .hero { padding: 24px 12px; } .card { padding: 14px; } .pipeline { grid-template-columns: repeat(3, 1fr); } .run-meta { gap: 4px; } .run-chip { font-size: 0.7rem; padding: 3px 7px; } }
  @media print { .hero { background: #1e293b !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; } body { background: white; } .card { box-shadow: none; border: 1px solid #e2e8f0; } }
</style>"""


def _fmt(val, fmt_spec: str = "") -> str:
    if val == "-" or val is None:
        return "-"
    try:
        return format(float(val), fmt_spec) if fmt_spec else str(val)
    except (ValueError, TypeError):
        return str(val)


def _metric_html(value, label, status: str = "") -> str:
    cls = f"metric {status}".strip()
    return f'<div class="{cls}"><div class="value">{value}</div><div class="label">{label}</div></div>'


def _badge(status: str, text: str) -> str:
    cls = {"ok": "badge-ok", "warn": "badge-warn", "fail": "badge-fail"}.get(status, "badge-ok")
    return f'<span class="badge {cls}">{text}</span>'


def _img_tag(path: Optional[str], alt: str, description: str = "", priority: bool = False) -> str:
    if path is None or not Path(path).exists():
        return ""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    priority_cls = " priority" if priority else ""
    return (
        f'<section class="image-card{priority_cls}">'
        f'<h3>{alt}</h3>'
        f'<p class="meta" style="color:#64748b;margin-bottom:8px">{description}</p>'
        f'<div class="img-container"><img src="data:image/png;base64,{data}" alt="{alt}"></div>'
        f'</section>'
    )


def _render_ai_markdown(text: str) -> str:
    """Simple markdown → HTML renderer for AI analysis text."""
    import html as _html
    lines = text.strip().splitlines()
    out: list[str] = []
    in_ul = False

    for raw_line in lines:
        line = raw_line.rstrip()

        # --- headings ---
        if line.startswith("### "):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.startswith("## "):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("# "):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<h2>{_inline(line[2:])}</h2>")

        # --- horizontal rule ---
        elif re.match(r"^-{3,}$", line) or re.match(r"^\*{3,}$", line):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append("<hr>")

        # --- blockquote ---
        elif line.startswith("> "):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<blockquote>{_inline(line[2:])}</blockquote>")

        # --- unordered list ---
        elif re.match(r"^[-*+]\s", line):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline(line[2:])}</li>")

        # --- numbered list ---
        elif re.match(r"^\d+\.\s", line):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            content = re.sub(r"^\d+\.\s", "", line)
            out.append(f"<li>{_inline(content)}</li>")

        # --- blank line ---
        elif line.strip() == "":
            if in_ul:
                out.append("</ul>")
                in_ul = False

        # --- paragraph ---
        else:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<p>{_inline(line)}</p>")

    if in_ul:
        out.append("</ul>")

    return "\n".join(out)


def _inline(text: str) -> str:
    """Process inline markdown: **bold**, *italic*, `code`."""
    import html as _html
    t = _html.escape(text)
    # bold  **...**
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    # italic  *...*
    t = re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)
    # inline code  `...`
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


class ReportGenerator:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)

    def generate(self, result: PipelineExecutionResult, *,
                 chrom: str = "chr21",
                 resolution: int = 10000,
                 config: Optional[Dict] = None,
                 ai_analysis: Optional[str] = None) -> str:
        summary = result.metrics.get("summary", {})
        evaluation = result.metrics.get("evaluation")
        artifacts = result.artifacts
        local_evidence_path = self.output_dir / "top_loop_local_evidence.png"
        loops_detected = int(summary.get("loops_detected", result.loops_detected) or 0)
        tads_detected = int(summary.get("tads_detected", 0) or 0)
        apa_p2ll = float(summary.get("apa_p2ll", 0) or 0)
        apa_z = float(summary.get("apa_z_score", 0) or 0)
        fit_score = float(summary.get("tensor_fit_score", 0) or 0)
        quality_status = "ok" if apa_p2ll >= 2 and apa_z >= 2 else "warn" if apa_p2ll >= 1.5 or apa_z >= 1 else "fail"
        quality_text = (
            "Loop 富集信号较好，可作为候选展示结果。"
            if quality_status == "ok"
            else "Loop 富集有一定信号，但仍建议结合 APA 图和金标准验证谨慎解读。"
            if quality_status == "warn"
            else "Loop 富集较弱，不建议作为主要展示结果。"
        )
        data_config = (config or {}).get("data", {}) if isinstance(config, dict) else {}
        input_path = (data_config.get("cool_path") or (config or {}).get("cool_path")) if isinstance(config, dict) else None
        gt_path = data_config.get("gt_path") or summary.get("gold_standard_path")
        enrichment_text = (
            "strong aggregate loop support"
            if quality_status == "ok"
            else "limited aggregate loop support"
            if quality_status == "warn"
            else "weak aggregate loop support"
        )

        # Summary metrics
        summary_metrics = "".join([
            _metric_html(tads_detected, "TADs"),
            _metric_html(f"{fit_score:.1f}%", "Tensor Fit", "ok" if fit_score >= 60 else "warn" if fit_score >= 40 else "fail"),
            _metric_html(loops_detected, "Loops"),
            _metric_html(f"{apa_p2ll:.2f}", "APA P2LL", "ok" if apa_p2ll >= 2 else "warn" if apa_p2ll >= 1.5 else "fail"),
            _metric_html(f"{apa_z:.2f}", "APA Z-score", "ok" if apa_z >= 3 else "warn" if apa_z >= 1 else "fail"),
        ])

        # Detection metrics
        sr_res = summary.get("tensor_sr_resolution", resolution)
        sr_r2 = summary.get("tensor_sr_r2", "-")
        sr_snr = summary.get("tensor_sr_snr_db", "-")
        sr_active = int(sr_res) < int(resolution) if str(sr_res).isdigit() and str(resolution).isdigit() else False
        sr_label_r2 = "SR R\u00b2" if sr_active else "Recon R\u00b2 (no SR)"
        sr_label_snr = "SR SNR (dB)" if sr_active else "Recon SNR (no SR)"
        sr_note = "" if sr_active else '\n      <div class="note">SR 分辨率与输入相同（未实际超分辨率），R\u00b2 与 SNR 标记为 N/A，不适用超分辨率效果评估。</div>'
        # When SR is not active, the tensor engine returns placeholder defaults (R²=1.0, SNR=100.0)
        # Show "N/A" instead to avoid misleading the reader
        if not sr_active:
            sr_r2_display = "N/A"
            sr_snr_display = "N/A"
        else:
            sr_r2_display = _fmt(sr_r2, ".3f")
            sr_snr_display = _fmt(sr_snr, ".1f")
        detection_metrics = "".join([
            _metric_html(sr_r2_display, sr_label_r2),
            _metric_html(sr_snr_display, sr_label_snr),
            _metric_html(str(sr_res), "SR Resolution"),
            _metric_html(f"{result.elapsed:.1f}s", "Elapsed"),
        ])

        evidence_section = ""
        if "evidence_high_count" in summary:
            high = int(summary.get("evidence_high_count", 0) or 0)
            medium = int(summary.get("evidence_medium_count", 0) or 0)
            low = int(summary.get("evidence_low_count", 0) or 0)
            ev_median = float(summary.get("evidence_score_median", 0) or 0)
            evidence_section = f"""
  <h2>Loop Evidence Profile</h2>
  <div class="card">
    <div class="grid">
      {_metric_html(high, "High evidence", "ok" if high > 0 else "")}
      {_metric_html(medium, "Medium evidence", "warn" if medium > 0 else "")}
      {_metric_html(low, "Low evidence", "fail" if low > high else "warn" if low > 0 else "")}
      {_metric_html(f"{ev_median:.3f}", "Median evidence score")}
    </div>
    <div class="note">
      Evidence profile 是 baseline-preserving 输出增强：只用于解释和排序，不改变 loop 坐标、数量、FDR、NMS 或 benchmark 评估。Low evidence loop 仍可能是真阳性，因此不建议直接删除。
    </div>
    <table>
      <thead><tr><th>Tier</th><th>Loop count</th><th>Interpretation</th></tr></thead>
      <tbody>
        <tr><td>{_badge("ok", "high")}</td><td>{high}</td><td>核心检测指标和上下文证据相对更强，适合作为优先展示候选。</td></tr>
        <tr><td>{_badge("warn", "medium")}</td><td>{medium}</td><td>具备 baseline 支持，但上下文证据或核心指标中等。</td></tr>
        <tr><td>{_badge("fail", "low")}</td><td>{low}</td><td>证据分数较低，仅表示解释置信度较低，不代表应自动过滤。</td></tr>
      </tbody>
    </table>
  </div>"""

        # Evaluation section
        eval_section = ""
        if evaluation:
            f1 = evaluation.get("f1", 0)
            in_range_f1 = evaluation.get("in_range_f1", 0)
            f1_badge = _badge("ok" if f1 > 0.1 else "warn" if f1 > 0.05 else "fail", f"F1={f1:.3f}")
            ir_badge = _badge("ok" if in_range_f1 > 0.3 else "warn" if in_range_f1 > 0.1 else "fail",
                              f"In-range F1={in_range_f1:.3f}")
            eval_section = f"""
  <h2>Evaluation vs Gold Standard</h2>
  <div class="card">
    <div class="grid">
      {_metric_html(_fmt(evaluation.get('precision', 0), '.3f'), "Precision")}
      {_metric_html(_fmt(evaluation.get('recall', 0), '.3f'), "Recall")}
      {_metric_html(_fmt(f1, '.3f'), "F1")}
      {_metric_html(_fmt(in_range_f1, '.3f'), "In-range F1")}
    </div>
    <p style="margin-top:12px">{f1_badge} {ir_badge}</p>
    <table style="margin-top:12px">
      <tr><td>TP</td><td>{evaluation.get('tp', 0)}</td></tr>
      <tr><td>FP</td><td>{evaluation.get('fp', 0)}</td></tr>
      <tr><td>FN</td><td>{evaluation.get('fn', 0)}</td></tr>
      <tr><td>In-range GT</td><td>{evaluation.get('in_range_gt', '-')}</td></tr>
    </table>
  </div>"""

        ai_section = ""
        if ai_analysis:
            rendered_ai = _render_ai_markdown(ai_analysis)
            ai_section = f"""
  <h2>AI Intelligent Interpretation</h2>
  <div class="card ai-card">
    <div class="ai-badge">DeepSeek AI Analysis</div>
    <div class="ai-intro">本节由 DeepSeek 基于本次运行的 metrics/config 自动生成，仅作为辅助解读；最终结论仍应结合原始图像、实验设计和人工复核。</div>
    <div class="ai-body">{rendered_ai}</div>
    <div class="ai-footer">此内容由 AI 自动生成，可能存在误差，请以实际实验数据为准</div>
  </div>"""

        # Parameter table
        param_rows = ""
        if config:
            flat = _flatten_dict(config)
            for k, v in flat.items():
                param_rows += f"<tr><td>{k}</td><td>{v}</td></tr>"

        # Images
        images_section = ""
        if artifacts.sci_full_comparison or artifacts.apa_analysis or artifacts.executive_summary:
            images_section = """
  <h2>Visualizations</h2>
  <div class="image-grid">
"""
            images_section += _img_tag(
                str(local_evidence_path),
                "Figure 1. Top Loop Local Evidence",
                "Top-scored loop 的局部 Hi-C contact map，青色圆圈标出检测锚点，展示每个 loop 的局部证据。",
                priority=True,
            )
            images_section += _img_tag(
                artifacts.top_loop_local_evidence,
                "Figure 2. Top Loop Local Evidence (artifact)",
                "Top-scored loop 的局部 Hi-C contact map（artifact 路径）。",
                priority=True,
            )
            images_section += _img_tag(
                artifacts.gt_loop_comparison,
                "Figure 3. LoopSE vs HiCCUPS Gold Standard",
                "预测 loop 与 HiCCUPS 金标准的空间对照；蓝色为 LoopSE 预测，绿色为 HiCCUPS，紫色表示 tolerance 内匹配。",
                priority=True,
            )
            images_section += _img_tag(
                artifacts.executive_summary,
                "Executive Summary",
                "总体摘要：原始矩阵、融合矩阵、检测矩阵和关键指标。",
                priority=True,
            )
            images_section += _img_tag(
                artifacts.sci_full_comparison,
                "Technical Appendix. Full Matrix Comparison",
                "算法调试图：Raw / Tensor / Manifold / Fusion 阶段对比，不建议作为主展示图。",
            )
            images_section += _img_tag(
                artifacts.sci_track_fusion,
                "Technical Appendix. Loop Track Fusion",
                "算法调试图：全染色体融合矩阵叠加 loop 弧线，主要用于排查坐标和全局分布。",
            )
            images_section += "  </div>"

        generated_at = datetime.now().astimezone()
        timestamp = generated_at.strftime("%Y-%m-%d %H:%M:%S %z")
        timezone_name = generated_at.tzname() or "local time"
        run_id = summary.get("run_id") or "-"
        output_dir = result.output_dir or "-"
        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LoopSE Report - {chrom} @ {resolution}bp</title>
{_CSS}
</head>
<body>
<header class="hero">
  <div class="container hero-grid">
    <div>
      <div class="kicker">LoopSE Hi-C Analysis Report</div>
      <h1>Run Result Report</h1>
      <p class="meta">{chrom} &middot; {resolution:,} bp resolution &middot; generated {timestamp} ({timezone_name})</p>
      <div class="run-meta">
        <span class="run-chip">Input: {Path(input_path).name if input_path else "-"}</span>
        <span class="run-chip">Loops: {loops_detected}</span>
        <span class="run-chip">TADs: {tads_detected}</span>
        <span class="run-chip">APA P2LL: {apa_p2ll:.2f}</span>
      </div>
    </div>
    <div class="verdict">
      <strong>Result interpretation</strong>
      <p>{quality_text}</p>
      <p style="margin-top:8px">{_badge(quality_status, f"APA P2LL={apa_p2ll:.2f}, Z={apa_z:.2f}")}</p>
    </div>
  </div>
</header>
<div class="container">

  <h2>Executive Overview</h2>
  <div class="two-col">
    <div class="card">
      <h3>Key findings</h3>
      <div class="finding-list">
        <div class="finding"><b>Structural signal recovered</b>Detected {loops_detected} candidate chromatin loops and {tads_detected} TAD-like domains on {chrom}.</div>
        <div class="finding"><b>Loop enrichment evidence</b>APA enrichment reached P2LL={apa_p2ll:.2f}, Z={apa_z:.2f}, indicating {enrichment_text}.</div>
        <div class="finding"><b>Recommended interpretation</b>{quality_text}</div>
      </div>
    </div>
    <div class="card">
      <h3>Dataset profile</h3>
      <table>
        <tbody>
          <tr><td>Assay</td><td>Hi-C contact matrix</td></tr>
          <tr><td>Input file</td><td>{input_path or "-"}</td></tr>
          <tr><td>Region</td><td>{chrom}</td></tr>
          <tr><td>Resolution</td><td>{resolution:,} bp</td></tr>
          <tr><td>Matrix bins</td><td>{summary.get("matrix_size_bins", "-")}</td></tr>
          <tr><td>Gold standard</td><td>{gt_path or "Not provided"}</td></tr>
          <tr><td>Output directory</td><td>{output_dir}</td></tr>
          <tr><td>Run ID</td><td>{run_id}</td></tr>
          <tr><td>Generated at</td><td>{timestamp} ({timezone_name})</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <h2>Quality Dashboard</h2>
  <div class="card">
    <div class="grid">
      {summary_metrics}
    </div>
    <div class="note">
      读图顺序：Top Loop Local Evidence → APA Analysis → Executive Summary。全染色体热图主要用于算法阶段诊断，不建议单独作为成果图。
    </div>
  </div>

  <h2>Analysis Workflow</h2>
  <div class="card">
    <div class="pipeline">
      <div class="step"><span>1</span><b>Matrix Loading</b><p>Read multi-resolution cooler contact map.</p></div>
      <div class="step"><span>2</span><b>Structural Entropy</b><p>Infer hierarchical TAD-like domains.</p></div>
      <div class="step"><span>3</span><b>Tensor Modeling</b><p>Recover low-rank structural signal.</p></div>
      <div class="step"><span>4</span><b>Manifold Fusion</b><p>Integrate denoised structural evidence.</p></div>
      <div class="step"><span>5</span><b>Loop Calling</b><p>Detect enriched chromatin contacts.</p></div>
    </div>
  </div>

  <h2>Loop Detection</h2>
  <div class="card">
    <div class="grid">
      {detection_metrics}
    </div>{sr_note}
  </div>

  {evidence_section}

  {ai_section}

  {eval_section}

  <details>
    <summary>Pipeline Parameters</summary>
    <div class="card">
      <table>
        <thead><tr><th>Parameter</th><th>Value</th></tr></thead>
        <tbody>{param_rows}</tbody>
      </table>
    </div>
  </details>

  {images_section}

  <footer>LoopSE &middot; Structural Entropy &amp; Super-Resolution Hi-C Loop Detection</footer>
</div>
</body>
</html>"""

        report_path = self.output_dir / "report.html"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html)

        logger.info(f"Report generated: {report_path}")
        return str(report_path)


def _flatten_dict(d: Dict, prefix: str = "", sep: str = ".") -> Dict[str, str]:
    items = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, key, sep))
        else:
            items[key] = str(v)
    return items
