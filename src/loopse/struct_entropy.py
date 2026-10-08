"""
StructEntropy Engine — 结构熵驱动的 TAD 识别与拓扑权重生成

核心功能:
1. 二维结构熵 (2D Structural Entropy) 计算
2. 层级 TAD (Hierarchical TAD) 识别 — 贪心合并策略
3. 一维熵 (1D Entropy) 计算与 TAD 边界打分
4. TAD mask 生成 — 软权重 (inter_tad_weight)
5. 熵权重矩阵 (entropy_weight) 生成 — 用于融合引擎

v4.0: 移除 NetworkX 依赖, O(N) 复杂度
v4.1: 贪心合并增加节点贡献 delta (_compute_node_delta)
v4.2: auto_best_bin 自动分辨率选择
v4.3: 软 TAD mask (inter_tad_weight=0.3)
v4.5: 修复二维结构熵社区级项权重 (体积 d_c → 割 g_c), 恢复分区依赖性
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger("loopse")


@dataclass
class TAD:
    """单个 TAD 区域"""
    start: int
    end: int
    level: int = 0
    entropy: float = 0.0
    merged_from: Optional[List[int]] = None


@dataclass
class StructEntropyConfig:
    """结构熵引擎配置"""
    max_levels: int = 3
    inter_tad_weight: float = 0.3  # 软 TAD mask, v4.3 从 0.0 改为 0.3
    min_tad_size: int = 5
    entropy_threshold: float = 0.1
    auto_best_bin: bool = False


class StructEntropyEngine:
    """
    结构熵引擎: 基于 DeDoc2 算法的 TAD 识别

    算法流程:
    1. 从 Hi-C 矩阵构建邻接图
    2. 计算二维结构熵 H²(X)
    3. 贪心合并: 每次选择使熵减少最多的相邻 TAD 对进行合并
    4. 层级 TAD: 在不同尺度上重复合并过程
    5. 生成 TAD mask 和熵权重矩阵
    """

    def __init__(self, config: Optional[StructEntropyConfig] = None):
        self.config = config or StructEntropyConfig()
        self.tads: List[TAD] = []
        self.tad_mask: Optional[np.ndarray] = None
        self.entropy_weight: Optional[np.ndarray] = None
        self._2d_entropy: float = 0.0

    def run(self, matrix: np.ndarray, resolution: int = 10000) -> Dict:
        """
        运行完整的结构熵分析管线

        Parameters
        ----------
        matrix : np.ndarray
            Hi-C 接触矩阵 (N×N)
        resolution : int
            当前分辨率 (bp)

        Returns
        -------
        dict with keys: tads, tad_mask, entropy_weight, entropy_2d
        """
        n = matrix.shape[0]
        logger.info(f"StructEntropy: matrix size {n}x{n}, resolution {resolution}")

        # Step 1: 初始化 TAD — 基于 1D 熵边界检测
        # v4.3 fix: 单 bin TAD 的熵=0 是全局最小值，贪心合并无法减少熵
        # 改用 1D 熵检测 TAD 边界，生成有意义的初始分区
        self.tads = self._init_tads_from_entropy(matrix)

        # Step 2: 计算初始二维结构熵
        self._2d_entropy = self._compute_2d_entropy(matrix, self.tads)

        # Step 3: 层级贪心合并
        for level in range(self.config.max_levels):
            self._greedy_merge(matrix, level + 1)
            logger.info(f"Level {level + 1}: {len(self.tads)} TADs, "
                        f"entropy={self._2d_entropy:.4f}")

        # Step 4: 生成 TAD mask
        self.tad_mask = self._generate_tad_mask(n)

        # Step 5: 生成熵权重矩阵
        self.entropy_weight = self._generate_entropy_weight(matrix)

        # Step 6: 展平层级 TAD 为 List[List[int]] 格式
        tad_list = self._flatten_tads()

        return {
            "tads": tad_list,
            "tad_mask": self.tad_mask,
            "entropy_weight": self.entropy_weight,
            "entropy_2d": self._2d_entropy,
        }

    def _init_tads_from_entropy(self, matrix: np.ndarray) -> List[TAD]:
        """
        基于 1D 熵边界检测初始化 TAD 分区

        v4.3: 替代单 bin 初始化
        策略: 计算 1D 熵曲线，在局部极大值处切分 TAD 边界
        """
        n = matrix.shape[0]
        entropy_1d = self.compute_1d_entropy(matrix)

        # 在 1D 熵局部极大值处切分边界
        min_tad = self.config.min_tad_size
        boundaries = [0]  # 起始边界

        for i in range(min_tad, n - min_tad):
            # 局部极大值检测
            if entropy_1d[i] > entropy_1d[i - 1] and entropy_1d[i] > entropy_1d[i + 1]:
                # 确保与上一个边界的距离 >= min_tad_size
                if i - boundaries[-1] >= min_tad:
                    boundaries.append(i)

        boundaries.append(n)  # 结束边界

        # 如果只检测到 1 个 TAD（均匀矩阵无边界），回退到等分初始化
        if len(boundaries) <= 2:
            n_tads = max(2, n // min_tad)
            step = n // n_tads
            boundaries = list(range(0, n, step))
            if boundaries[-1] != n:
                boundaries.append(n)
            logger.info(f"TAD init fallback to equal-split: {len(boundaries)-1} TADs")

        # 构建初始 TAD 列表
        tads = []
        for k in range(len(boundaries) - 1):
            tads.append(TAD(start=boundaries[k], end=boundaries[k + 1], level=0))

        logger.info(f"TAD init from 1D entropy: {len(tads)} TADs "
                    f"(boundaries at {boundaries[:10]}{'...' if len(boundaries) > 10 else ''})")
        return tads

    def _compute_2d_entropy(self, matrix: np.ndarray, tads: List[TAD]) -> float:
        """
        计算二维结构熵 H²(X)

        H²(X) = -Σ_c (g_c/D) log(V_c/D)           [社区级(模块)熵, g_c=割]
              + Σ_c (V_c/D) * H_c                    [节点级熵, V_c=d_c=体积]
        H_c   = -Σ_i∈c (d_i/d_c) log(d_i/d_c)

        v4.3 fix: 加入社区级熵项，合并社区时社区数减少 → 社区级熵下降 → delta 可为负
        v4.4 perf: 向量化消除 O(N²) Python 循环
        v4.5 fix: 社区级项权重由体积 d_c 改为割 g_c=d_c-Σ_{i,j∈c}A_ij。
                  用 d_c 会与节点级交叉项精确抵消, 使 H² 退化为全局一维度分布熵
                  (与分区无关); 用割 g_c 后 H² 真正依赖分区, 合并降熵才有意义。
        """
        degrees = matrix.sum(axis=1)
        d_total = degrees.sum()

        if d_total == 0:
            return 0.0

        entropy = 0.0
        for tad in tads:
            d_c = degrees[tad.start:tad.end].sum()
            if d_c == 0:
                continue
            p_c = d_c / d_total
            # 社区级(模块级)熵: -(g_c/D) * log(V_c/D), g_c=跨边界的割(依赖分区)
            internal = matrix[tad.start:tad.end, tad.start:tad.end].sum()
            g_c = d_c - internal
            entropy -= (g_c / d_total) * np.log(p_c)
            # 节点级熵: (d_c/D) * H_c  — 向量化
            d_members = degrees[tad.start:tad.end]
            mask = d_members > 0
            if mask.any():
                p = d_members[mask] / d_c
                h_c = -np.sum(p * np.log(p))
                entropy += p_c * h_c

        return entropy

    def _compute_node_delta(self, matrix: np.ndarray, tad_a: TAD, tad_b: TAD,
                            all_tads: List[TAD]) -> float:
        """
        计算合并两个相邻 TAD 后的熵变化 delta

        v4.3 fix: 包含社区级熵 + 节点级熵的完整 delta
        v4.4 perf: 向量化消除内层 Python 循环
        """
        degrees = matrix.sum(axis=1)
        d_total = degrees.sum()
        if d_total == 0:
            return 0.0

        def _community_entropy(start, end):
            """计算单个社区的熵贡献 (社区级 + 节点级)"""
            d_c = degrees[start:end].sum()
            if d_c == 0:
                return 0.0
            p_c = d_c / d_total
            # v4.5: 模块级项用割 g_c 加权, 合并相邻社区会消去内部边→改变 g_c→delta 依赖分区
            internal = matrix[start:end, start:end].sum()
            g_c = d_c - internal
            e = -(g_c / d_total) * np.log(p_c)
            d_members = degrees[start:end]
            mask = d_members > 0
            if mask.any():
                p = d_members[mask] / d_c
                e += p_c * (-np.sum(p * np.log(p)))
            return e

        entropy_before = (_community_entropy(tad_a.start, tad_a.end)
                         + _community_entropy(tad_b.start, tad_b.end))

        merged_start = min(tad_a.start, tad_b.start)
        merged_end = max(tad_a.end, tad_b.end)
        entropy_after = _community_entropy(merged_start, merged_end)

        return entropy_after - entropy_before

    def _greedy_merge(self, matrix: np.ndarray, level: int):
        """
        贪心合并: 每次选择使二维结构熵减少最多的相邻 TAD 对

        合并条件:
        1. delta < 0 (熵减少)
        2. 合并后 TAD 大小 >= min_tad_size

        v4.4 perf: 全向量化 — 批量计算所有相邻 TAD 对的 delta
        """
        max_iterations = 50
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            n_tads = len(self.tads)
            if n_tads <= 1:
                break

            degrees = matrix.sum(axis=1)
            d_total = degrees.sum()
            if d_total == 0:
                break

            # 预计算每个 TAD 的度数和
            tad_d_c = np.array([degrees[t.start:t.end].sum() for t in self.tads])
            # 预计算每个 TAD 的社区级熵贡献 (v4.5: 用割 g_c 而非体积 d_c 加权)
            tad_p_c = tad_d_c / d_total
            log_p_c = np.zeros_like(tad_p_c)
            np.log(tad_p_c, where=tad_p_c > 0, out=log_p_c)
            tad_g_c = np.array([
                tad_d_c[k] - matrix[t.start:t.end, t.start:t.end].sum()
                for k, t in enumerate(self.tads)
            ])
            tad_community_e = np.where(tad_p_c > 0, -(tad_g_c / d_total) * log_p_c, 0.0)

            # 预计算每个 TAD 的节点级熵贡献
            tad_node_e = np.zeros(n_tads, dtype=np.float64)
            for k in range(n_tads):
                t = self.tads[k]
                d_members = degrees[t.start:t.end]
                mask = d_members > 0
                if mask.any() and tad_d_c[k] > 0:
                    p = d_members[mask] / tad_d_c[k]
                    tad_node_e[k] = tad_p_c[k] * (-np.sum(p * np.log(p)))

            # 批量计算所有相邻 TAD 对的 delta
            # delta = entropy_after(merged) - entropy_before(a) - entropy_before(b)
            min_tad = self.config.min_tad_size
            deltas = np.zeros(n_tads - 1, dtype=np.float64)

            for i in range(n_tads - 1):
                tad_a = self.tads[i]
                tad_b = self.tads[i + 1]
                merged_size = tad_b.end - tad_a.start
                if merged_size < min_tad:
                    deltas[i] = 0.0
                    continue

                # entropy_before = community_e[a] + node_e[a] + community_e[b] + node_e[b]
                e_before = tad_community_e[i] + tad_node_e[i] + tad_community_e[i+1] + tad_node_e[i+1]

                # entropy_after = merged community_e + merged node_e
                d_merged = tad_d_c[i] + tad_d_c[i+1]
                p_merged = d_merged / d_total
                # v4.5: 合并块的割 g_merged (相邻块 [a.start:b.end] 的跨边界边)
                internal_merged = matrix[tad_a.start:tad_b.end, tad_a.start:tad_b.end].sum()
                g_merged = d_merged - internal_merged
                e_merged_community = -(g_merged / d_total) * np.log(p_merged) if p_merged > 0 else 0.0

                # Merged node entropy
                d_members_a = degrees[tad_a.start:tad_a.end]
                d_members_b = degrees[tad_b.start:tad_b.end]
                d_members = np.concatenate([d_members_a, d_members_b])
                mask = d_members > 0
                e_merged_node = 0.0
                if mask.any() and d_merged > 0:
                    p = d_members[mask] / d_merged
                    e_merged_node = p_merged * (-np.sum(p * np.log(p)))

                deltas[i] = (e_merged_community + e_merged_node) - e_before

            # 找到最佳合并对
            best_idx = int(np.argmin(deltas))
            best_delta = deltas[best_idx]

            if best_delta >= -self.config.entropy_threshold:
                break

            # v4.4: 额外保护 — 极小 delta 合并无意义, 停止
            if best_delta > -1e-6:
                break

            # 执行合并
            i = best_idx
            j = best_idx + 1
            tad_a = self.tads[i]
            tad_b = self.tads[j]
            merged_tad = TAD(
                start=tad_a.start,
                end=tad_b.end,
                level=level,
                entropy=tad_a.entropy + tad_b.entropy + best_delta,
                merged_from=[i, j],
            )
            self.tads.pop(j)
            self.tads[i] = merged_tad
            self._2d_entropy += best_delta

    def _generate_tad_mask(self, n: int) -> np.ndarray:
        """
        生成 TAD mask 矩阵

        同一 TAD 内: mask = 1.0
        不同 TAD 间: mask = inter_tad_weight (v4.3: 0.3, 之前: 0.0)
        """
        mask = np.full((n, n), self.config.inter_tad_weight, dtype=np.float64)

        for tad in self.tads:
            mask[tad.start:tad.end, tad.start:tad.end] = 1.0

        # 对称化
        mask = (mask + mask.T) / 2.0
        return mask

    def _generate_entropy_weight(self, matrix: np.ndarray) -> np.ndarray:
        """
        生成熵权重矩阵 — 用于融合引擎

        权重 = 1 - local_entropy / max_entropy
        local_entropy 基于 2D 窗口内的接触分布

        v4.4 perf: 向量化消除 O(N²) Python 循环
        """
        n = matrix.shape[0]
        weight = np.ones((n, n), dtype=np.float64)

        # 使用 TAD 内的局部熵作为权重
        degrees = matrix.sum(axis=1)
        d_total = degrees.sum()

        if d_total == 0:
            return weight

        for tad in self.tads:
            d_members = degrees[tad.start:tad.end]
            d_c = d_members.sum()
            if d_c == 0:
                continue

            # 向量化计算 TAD 内的局部熵
            mask = d_members > 0
            local_entropy = 0.0
            if mask.any():
                p = d_members[mask] / d_c
                local_entropy = -np.sum(p * np.log(p))

            # 归一化权重: 低熵 = 高权重
            tad_size = tad.end - tad.start
            max_entropy = np.log(tad_size) if tad_size > 1 else 1.0
            w = 1.0 - local_entropy / max_entropy if max_entropy > 0 else 1.0

            # 向量化填充 TAD 内权重
            weight[tad.start:tad.end, tad.start:tad.end] = np.maximum(
                weight[tad.start:tad.end, tad.start:tad.end], w
            )

        # 对称化
        weight = (weight + weight.T) / 2.0
        return weight

    def _flatten_tads(self) -> List[List[int]]:
        """
        将层级 TAD 展平为 List[List[int]] 格式

        v4.2 修复: 从 List[Dict] 改为 List[List[int]]
        每个 TAD 表示为 [start, end]
        """
        result = []
        for tad in self.tads:
            result.append([tad.start, tad.end])
        return result

    @staticmethod
    def compute_1d_entropy(matrix: np.ndarray) -> np.ndarray:
        """
        计算一维熵 — 用于 TAD 边界打分

        在每个 bin 位置计算左右窗口的接触分布熵,
        边界处熵值较高 (左右分布差异大)

        v4.4 perf: 向量化 — 使用 cumsum 替代 O(N³) 循环
        """
        n = matrix.shape[0]
        entropy_1d = np.zeros(n, dtype=np.float64)
        window = max(5, n // 20)

        # 预计算累积和矩阵 (用于快速区域求和)
        # cumsum[i,j] = sum of matrix[0:i, 0:j]
        cs = np.zeros((n + 1, n + 1), dtype=np.float64)
        cs[1:, 1:] = np.cumsum(np.cumsum(matrix, axis=0), axis=1)

        def _region_sum(r0, c0, r1, c1):
            """计算 matrix[r0:r1, c0:c1] 的和, 使用累积和"""
            return cs[r1, c1] - cs[r0, c1] - cs[r1, c0] + cs[r0, c0]

        for i in range(n):
            left_start = max(0, i - window)
            right_end = min(n, i + window)

            left = _region_sum(left_start, left_start, i, i)
            right = _region_sum(i, i, right_end, right_end)
            cross = _region_sum(left_start, i, i, right_end)

            total = left + right + cross
            if total == 0:
                continue

            p_left = left / total
            p_right = right / total
            p_cross = cross / total

            for p in [p_left, p_right, p_cross]:
                if p > 0:
                    entropy_1d[i] -= p * np.log(p)

        return entropy_1d

    @staticmethod
    def auto_select_resolution(matrix: np.ndarray) -> int:
        """
        自动选择最佳分辨率

        基于矩阵稀疏度和信号质量评估
        """
        n = matrix.shape[0]
        sparsity = (matrix == 0).sum() / (n * n)

        if sparsity > 0.95:
            return 50000  # 极稀疏, 50kb
        elif sparsity > 0.8:
            return 25000  # 稀疏, 25kb
        elif sparsity > 0.5:
            return 10000  # 中等, 10kb
        else:
            return 5000   # 密集, 5kb
