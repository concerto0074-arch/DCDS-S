#!/usr/bin/env python
"""一键运行全部 7 张论文图的独立绘图脚本。

用法:
    python plot_all.py          # 跑全部
    python plot_all.py 1 3 5    # 只跑第 1、3、5 张

输出到 output/ 目录，文件名与论文 figures/ 一致。
"""
import subprocess
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parent

SCRIPTS = [
    ("Figure 1", "plot_fig1_se_comparison_heatmap.py", "fig_se_comparison_heatmap.png"),
    ("Figure 2", "plot_fig2_error_bound.py", "fig_error_bound_verification.png"),
    ("Figure 3", "plot_fig3_entropy_kl.py", "fig_entropy_kl_diagnosis.png"),
    ("Figure 4", "plot_fig4_spectral_adaptive.py", "fig_spectral_adaptive_overview.png"),
    ("Figure 5", "plot_fig5_epsilon_sensitivity.py", "fig_epsilon_sensitivity.png"),
    ("Figure 6", "plot_fig6_safety_valve.py", "fig_safety_valve_scatter.png"),
    ("Figure 7", "plot_fig7_reff_radar.py", "fig_reff_radar_overview.png"),
]


def main():
    # 选择要跑的脚本
    if len(sys.argv) > 1:
        indices = [int(x) - 1 for x in sys.argv[1:]]
        scripts = [SCRIPTS[i] for i in indices]
    else:
        scripts = SCRIPTS

    py = sys.executable
    ok, fail = 0, 0
    for label, script, outname in scripts:
        script_path = STUDIO / script
        print(f"\n{'='*50}")
        print(f"  {label} — {script}")
        print(f"{'='*50}")
        ret = subprocess.run([py, str(script_path)], cwd=str(STUDIO))
        if ret.returncode == 0:
            out_path = STUDIO / "output" / outname
            if out_path.exists():
                size_kb = out_path.stat().st_size / 1024
                print(f"  -> {outname} ({size_kb:.0f} KB)")
            ok += 1
        else:
            print(f"  !! FAILED (exit code {ret.returncode})")
            fail += 1

    print(f"\n{'='*50}")
    print(f"  Done: {ok} ok, {fail} failed")
    print(f"  Output: {STUDIO / 'output'}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
