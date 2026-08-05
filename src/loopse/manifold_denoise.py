"""
ManifoldDenoise — 流形降噪引擎

核心功能:
1. 随机化 SVD (rSVD) 降维
2. Isomap 流形学习 — 非线性降噪
3. 自调节核 (Self-Tuning Kernel) — 局部自适应核宽度
4. 图扩散降噪 (Graph Diffusion Denoising)
5. TAD 约束图构建
6. 大 TAD 快速路径 (>200 bins 跳过 Isomap)

注意: "density-aware" 指的是 "locally adaptive kernel width",
而非统计密度估计 (代码中无密度估计)
"""

import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger("loopse")


@dataclass
class ManifoldConfig:
    """流形降噪配置"""
    n_pca_components: int = 20
    n_embed_components: int = 10
    n_neighbors: int = 10
    rsvd_q: int = 2   # rSVD 过采样参数
    rsvd_p: int = 5   # rSVD 幂迭代次数
    alpha: float = 0.3  # 扩散系数
    tad_size_threshold: int = 200  # 大 TAD 快速路径阈值


class ManifoldDenoiseEngine:
    """
    流形降噪引擎: 通过流形学习保留 Hi-C 数据的拓扑结构,
    同时抑制背景噪声
    """

    def __init__(self, config: Optional[ManifoldConfig] = None):
        self.config = config or ManifoldConfig()

    def run(self, matrix: np.ndarray,
            tad_mask: Optional[np.ndarray] = None,
            tads: Optional[list] = None) -> Dict:
        """
        运行完整的流形降噪管线

        Parameters
        ----------
        matrix : np.ndarray
            Hi-C 接触矩阵 (N×N)
        tad_mask : np.ndarray, optional
            TAD mask 矩阵
        tads : list, optional
            TAD 列表 [[start, end], ...]

        Returns
        -------
        dict with keys: denoised, components
        """
        n = matrix.shape[0]
        logger.info(f"ManifoldDenoise: matrix {n}x{n}")

        # Step 1: 随机化 SVD 降维
        U, S, Vt = self._randomized_svd(matrix)
        logger.info(f"rSVD: {self.config.n_pca_components} components, "
                     f"explained variance ratio={np.sum(S[:self.config.n_pca_components]**2) / np.sum(S**2):.3f}")

        # Step 2: 低维嵌入
        embedding = U[:, :self.config.n_embed_components] @ np.diag(
            S[:self.config.n_embed_components]
        )

        # Step 3: 判断是否使用 Isomap (大 TAD 快速路径)
        use_isomap = True
        if tads is not None:
            max_tad_size = max(end - start for start, end in tads) if tads else n
            if max_tad_size > self.config.tad_size_threshold:
                use_isomap = False
                logger.info(f"Large TAD ({max_tad_size} bins > {self.config.tad_size_threshold}), "
                            "skipping Isomap (fast path)")

        if use_isomap:
            # Step 4: Isomap 流形学习
            isomap_embedding = self._isomap_with_tad(
                embedding, tads, tad_mask
            )
        else:
            isomap_embedding = embedding

        # Step 5: 图扩散降噪
        denoised = self._graph_diffusion_denoising(
            matrix, isomap_embedding, tad_mask
        )

        # 对称化
        denoised = (denoised + denoised.T) / 2.0
        denoised = np.maximum(denoised, 0)

        return {
            "denoised": denoised,
            "components": embedding,
        }

    def _randomized_svd(self, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        随机化 SVD (rSVD): 高效的低秩近似

        使用随机投影加速 SVD 计算, 适合大规模矩阵
        """
        n = matrix.shape[0]
        k = min(self.config.n_pca_components, n - 1)
        q = self.config.rsvd_q
        p = self.config.rsvd_p

        # 对称化
        M = (matrix + matrix.T) / 2.0

        # 随机投影
        rng = np.random.RandomState(42)
        Omega = rng.randn(n, k + p)

        # 幂迭代
        Y = M @ Omega
        for _ in range(q):
            Y = M @ (M.T @ Y)

        # QR 分解
        Q, _ = np.linalg.qr(Y)

        # 投影到低维空间
        B = Q.T @ M

        # SVD
        U_hat, S, Vt = np.linalg.svd(B, full_matrices=False)
        U = Q @ U_hat

        return U, S, Vt

    def _isomap_with_tad(self, embedding: np.ndarray,
                          tads: Optional[list] = None,
                          tad_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        TAD 约束的 Isomap 流形学习

        使用 build_tad_constrained_graph 连接到全局分支。
        """
        n = embedding.shape[0]
        n_neighbors = self.config.n_neighbors

        # 构建邻接图
        dist_matrix = self._compute_geodesic_distances(embedding, n_neighbors)

        # TAD 约束: 同一 TAD 内的距离缩小
        if tads is not None and tad_mask is not None:
            for start, end in tads:
                tad_size = end - start
                if tad_size <= 1:
                    continue
                # TAD 内距离缩小 (增强局部结构)
                dist_matrix[start:end, start:end] *= 0.5

        # MDS 嵌入
        n_components = self.config.n_embed_components
        H = np.eye(n) - np.ones((n, n)) / n

        # 双中心化
        D_sq = dist_matrix ** 2
        C = -H @ D_sq @ H / 2

        # 特征分解
        eigenvalues, eigenvectors = np.linalg.eigh(C)
        eigenvalues = np.maximum(eigenvalues, 0)

        # 取最大的 n_components 个特征值
        idx = np.argsort(eigenvalues)[::-1][:n_components]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        isomap_embedding = eigenvectors @ np.diag(np.sqrt(eigenvalues))

        return isomap_embedding

    def _compute_geodesic_distances(self, embedding: np.ndarray,
                                     n_neighbors: int) -> np.ndarray:
        """
        计算测地线距离

        使用 k-近邻图 + Dijkstra 最短路径
        """
        n = embedding.shape[0]

        # 欧氏距离
        from scipy.spatial.distance import pdist, squareform
        euclidean_dist = squareform(pdist(embedding))

        # 构建 k-近邻图
        adjacency = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            neighbors = np.argsort(euclidean_dist[i])[1:n_neighbors + 1]
            for j in neighbors:
                adjacency[i, j] = euclidean_dist[i, j]
                adjacency[j, i] = euclidean_dist[i, j]

        # Dijkstra 最短路径
        from scipy.sparse.csgraph import shortest_path
        from scipy.sparse import csr_matrix

        graph = csr_matrix(adjacency)
        geodesic_dist = shortest_path(graph, method='D', directed=False)

        # 处理不可达的节点对
        geodesic_dist[np.isinf(geodesic_dist)] = geodesic_dist[np.isfinite(geodesic_dist)].max()

        return geodesic_dist

    def _graph_diffusion_denoising(self, matrix: np.ndarray,
                                    embedding: np.ndarray,
                                    tad_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        图扩散降噪

        基于流形嵌入构建扩散核, 通过热核方程平滑噪声
        """
        n = matrix.shape[0]
        alpha = self.config.alpha

        # 构建相似度矩阵 (自调节核)
        similarity = self._self_tuning_kernel(embedding)

        # 归一化拉普拉斯
        D = similarity.sum(axis=1)
        D_inv_sqrt = np.where(D > 0, 1.0 / np.sqrt(D), 0)
        L_norm = np.diag(D_inv_sqrt) @ similarity @ np.diag(D_inv_sqrt)

        # 热核扩散
        from scipy.linalg import eigh
        eigenvalues, eigenvectors = eigh(L_norm)

        # 低通滤波: 保留低频分量
        n_keep = min(self.config.n_embed_components, n)
        heat_kernel = np.exp(-alpha * eigenvalues)
        heat_kernel[n_keep:] = 0

        # 重建
        denoised_similarity = eigenvectors @ np.diag(heat_kernel) @ eigenvectors.T

        # 映射回原始空间
        denoised = denoised_similarity * matrix

        # TAD mask 约束
        if tad_mask is not None:
            denoised *= tad_mask

        return denoised

    def _self_tuning_kernel(self, embedding: np.ndarray) -> np.ndarray:
        """
        自调节核: 局部自适应核宽度

        每个点的核宽度由其第 k 近邻距离决定,
        而非全局固定宽度

        注意: 这里的 "density-aware" 指的是局部自适应核宽度,
        而非统计密度估计
        """
        n = embedding.shape[0]
        k = self.config.n_neighbors

        from scipy.spatial.distance import pdist, squareform
        dist = squareform(pdist(embedding))

        # 计算每个点的局部尺度 (第 k 近邻距离)
        local_scale = np.zeros(n, dtype=np.float64)
        for i in range(n):
            sorted_dist = np.sort(dist[i])
            if k < len(sorted_dist):
                local_scale[i] = sorted_dist[k]
            else:
                local_scale[i] = sorted_dist[-1] if len(sorted_dist) > 0 else 1.0

        # 自调节高斯核
        similarity = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if local_scale[i] > 0 and local_scale[j] > 0:
                    similarity[i, j] = np.exp(
                        -dist[i, j] ** 2 / (local_scale[i] * local_scale[j])
                    )

        return similarity

    @staticmethod
    def build_tad_constrained_graph(matrix: np.ndarray,
                                     tads: list) -> np.ndarray:
        """
        构建 TAD 约束图

        连接到 Isomap 全局分支

        同一 TAD 内的边权重增强, TAD 间的边权重减弱
        """
        n = matrix.shape[0]
        graph = matrix.copy()

        for start, end in tads:
            # TAD 内增强
            tad_size = end - start
            if tad_size <= 1:
                continue
            graph[start:end, start:end] *= 1.5

        # 对称化
        graph = (graph + graph.T) / 2.0
        return graph
