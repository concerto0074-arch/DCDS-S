#!/usr/bin/env python
"""生成合成 Hi-C 矩阵用于管线验证（含已知 loop 信号）"""
import numpy as np, cooler, os, pandas as pd

np.random.seed(42)
N = 500
res = 10000

# distance-dependent contact decay
d = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
decay = 50.0 / (1 + d * 0.03)
noise = np.random.exponential(0.3, (N, N))
m = decay + (noise + noise.T) / 2

# 注入 10 个已知 loop 信号（增强信号强度）
loops = [
    (50, 200), (80, 300), (120, 350), (60, 280), (150, 400),
    (100, 320), (30, 180), (170, 420), (200, 450), (90, 250),
]
for i, j in loops:
    for di in range(-2, 3):
        for dj in range(-2, 3):
            if 0 <= i + di < N and 0 <= j + dj < N:
                m[i + di, j + dj] += 50.0  # 增强到 50
                m[j + dj, i + di] += 50.0

m = (m + m.T) / 2
np.fill_diagonal(m, m.diagonal() * 2)
m = np.maximum(m, 0)

bins_df = pd.DataFrame(
    [("chr21", i * res, (i + 1) * res) for i in range(N)],
    columns=["chrom", "start", "end"],
)
pixels = []
for i in range(N):
    for j in range(i, N):
        if m[i, j] > 0.1:
            pixels.append((i, j, float(m[i, j])))
pix_df = pd.DataFrame(pixels, columns=["bin1_id", "bin2_id", "count"])

out = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "synthetic_chr21_10kb.cool")
out = os.path.normpath(out)
if os.path.exists(out):
    os.remove(out)
cooler.create_cooler(out, bins_df, pix_df)
c2 = cooler.Cooler(out)
print(f"Created: {out} ({os.path.getsize(out)/1e6:.1f} MB)")
print(f"  resolution={c2.binsize}, chroms={c2.chromnames}, shape={c2.matrix().shape}")
print(f"  injected loops at: {loops}")
