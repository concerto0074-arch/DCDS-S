"""
TensorEngine — 张量分解与超分辨率重建引擎

核心功能:
1. 多副本堆叠构建 3D 张量 (N×N×R)
2. 随机化 CP 分解 (NCP) — 缺失值填补
3. 质量门控超分辨率 (Quality-Gated SR)
4. 低分辨率一致性修正 (Block-Mean Correction)
5. 结构保持增强 (Structure-Preserving Sharpening)
6. 内存保护 — 防止 OOM
"""

import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger("loopse")

# Optional tensorly dependency
try:
    import tensorly as tl
    # tensorly >= 0.8: non_negative_parafac is a separate function
    # tensorly < 0.8: use parafac(non_negative=True)
    try:
        from tensorly.decomposition import non_negative_parafac as ncp
        _NCP_AVAILABLE = True
    except ImportError:
        from tensorly.decomposition import parafac as ncp
        _NCP_AVAILABLE = False  # fallback: plain CP without non-neg constraint
    # Tucker decomposition
    try:
        from tensorly.decomposition import tucker
        _TUCKER_AVAILABLE = True
    except ImportError:
        _TUCKER_AVAILABLE = False
    HAS_TENSORLY = True
except ImportError:
    HAS_TENSORLY = False
    _NCP_AVAILABLE = False
    _TUCKER_AVAILABLE = False
    logger.warning("tensorly not available, using SVD fallback")


@dataclass
class TensorConfig:
    """张量引擎配置"""
    rank: int = 0  # 0 = 自动选择
    n_replicas: int = 5
    target_res: int = 1000  # 目标超分分辨率 (bp)
    min_sr_fit_score: float = 60.0
    high_conf_sr_fit_score: float = 80.0
    min_sr_r2: float = 0.95
    min_sr_snr_db: float = 8.0
    small_matrix_full_sr_min_bins: int = 300
    seed: int = 42
    normalize: bool = False
    decomposition_method: str = "auto"  # auto, cp, tucker, robust_pca
    robust_pca_lambda: float = 1.0  # Robust PCA lambda
    robust_pca_max_iter: int = 100
    use_randomized_tucker: bool = True  # Use randomized Tucker to avoid OOM on large tensors
    n_oversamples: int = 10  # Number of oversamples for randomized SVD
    n_power_iterations: int = 2 # Number of power iterations for randomized SVD


class TensorEngine:
    """
    张量分解引擎: 通过 CP 分解填补稀疏 Hi-C 矩阵的缺失值,
    并通过质量门控超分辨率提升分辨率
    """

    def __init__(self, config: Optional[TensorConfig] = None):
        self.config = config or TensorConfig()
        self.last_fit_score: float = 0.0
        self._reconstructed: Optional[np.ndarray] = None

    def run(self, matrix: np.ndarray, tad_mask: Optional[np.ndarray] = None,
            current_resolution: int = 10000) -> Dict:
        """
        运行完整的张量分解管线

        Parameters
        ----------
        matrix : np.ndarray
            Hi-C 接触矩阵 (N×N)
        tad_mask : np.ndarray, optional
            TAD mask 矩阵
        current_resolution : int
            当前分辨率 (bp)

        Returns
        -------
        dict with keys: reconstructed, fit_score, sr_matrix, sr_resolution
        """
        n = matrix.shape[0]
        logger.info(f"TensorEngine: matrix {n}x{n}, resolution {current_resolution}")

        # Step 1: 构建多副本张量
        tensor = self._build_tensor(matrix)

        # Step 2: 张量分解 (多种方法)
        method = self.config.decomposition_method
        if method == "auto":
            if HAS_TENSORLY and _TUCKER_AVAILABLE:
                # 智能选择: Tucker 优先（更好的表达能力）
                if self.config.use_randomized_tucker:
                    reconstructed, fit_score = self._randomized_tucker_decomposition(tensor)
                else:
                    reconstructed, fit_score = self._tucker_decomposition(tensor)
            elif HAS_TENSORLY:
                reconstructed, fit_score = self._ncp_decomposition(tensor)
            else:
                reconstructed, fit_score = self._svd_fallback(matrix)
        elif method == "tucker":
            if HAS_TENSORLY and _TUCKER_AVAILABLE:
                if self.config.use_randomized_tucker:
                    reconstructed, fit_score = self._randomized_tucker_decomposition(tensor)
                else:
                    reconstructed, fit_score = self._tucker_decomposition(tensor)
            else:
                logger.warning("Tucker decomposition not available, falling back to SVD")
                reconstructed, fit_score = self._svd_fallback(matrix)
        elif method == "robust_pca":
            reconstructed, fit_score = self._robust_tensor_pca(tensor)
        elif method == "cp":
            if HAS_TENSORLY:
                reconstructed, fit_score = self._ncp_decomposition(tensor)
            else:
                reconstructed, fit_score = self._svd_fallback(matrix)
        else:
            # fallback
            if HAS_TENSORLY:
                reconstructed, fit_score = self._ncp_decomposition(tensor)
            else:
                reconstructed, fit_score = self._svd_fallback(matrix)

        self.last_fit_score = fit_score
        self._reconstructed = reconstructed

        # Step 3: 质量门控超分辨率
        sr_result = self._quality_gated_super_resolution(
            reconstructed, current_resolution, tad_mask
        )

        return {
            "reconstructed": reconstructed,
            "fit_score": fit_score,
            "sr_matrix": sr_result["matrix"],
            "sr_resolution": sr_result["resolution"],
            "sr_quality": sr_result["quality"],
        }

    def _build_tensor(self, matrix: np.ndarray) -> np.ndarray:
        """
        构建多副本 3D 张量

        通过添加不同噪声水平的副本来增加冗余信息,
        有助于 CP 分解的稳定性
        """
        n = matrix.shape[0]
        n_rep = self.config.n_replicas
        tensor = np.zeros((n, n, n_rep), dtype=np.float64)

        rng = np.random.RandomState(self.config.seed)
        for r in range(n_rep):
            noise_level = 0.01 * (r + 1)
            noise = rng.random((n, n)) * noise_level * matrix.max()
            tensor[:, :, r] = matrix + noise

        # 对称化每个切片
        for r in range(n_rep):
            tensor[:, :, r] = (tensor[:, :, r] + tensor[:, :, r].T) / 2.0

        return tensor

    def _ncp_decomposition(self, tensor: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        非负 CP 分解 (NCP)

        张量在计算前转换为 float64，避免非浮点 dtype 导致的错误。
        """
        n = tensor.shape[0]

        # 确定秩
        rank = self.config.rank if self.config.rank > 0 else min(n // 10, 20)
        rank = max(rank, 3)

        # 强制 float64
        tensor_f64 = tl.tensor(tensor.astype(np.float64))

        try:
            ncp_kwargs = dict(
                rank=rank,
                n_iter_max=100,
                init='random',
                random_state=self.config.seed,
                verbose=False,
            )
            # non_negative_parafac does not accept 'init' in some versions
            if _NCP_AVAILABLE:
                ncp_kwargs.pop('init', None)
            weights, factors = ncp(tensor_f64, **ncp_kwargs)
            mode_label = "NCP" if _NCP_AVAILABLE else "CP (non_negative_parafac unavailable)"
            logger.info(f"Tensor decomposition: {mode_label}, rank={rank}")
            # 从 CP 因子重建
            reconstructed = self._reconstruct_from_factors(weights, factors, n)
            fit_score = self._compute_fit_score(tensor, reconstructed)

        except Exception as e:
            logger.warning(f"NCP decomposition failed: {e}, falling back to SVD")
            # SVD fallback on the mean slice
            mean_slice = tensor.mean(axis=2)
            reconstructed, fit_score = self._svd_fallback(mean_slice)

        return reconstructed, fit_score

    def _reconstruct_from_factors(self, weights, factors, n: int) -> np.ndarray:
        """从 CP 因子重建矩阵 (使用第一个和第二个因子的外积)"""
        A = factors[0].numpy() if hasattr(factors[0], 'numpy') else np.array(factors[0])
        B = factors[1].numpy() if hasattr(factors[1], 'numpy') else np.array(factors[1])

        rank = A.shape[1]
        reconstructed = np.zeros((n, n), dtype=np.float64)
        for r in range(rank):
            reconstructed += np.outer(A[:, r], B[:, r])

        # 对称化
        reconstructed = (reconstructed + reconstructed.T) / 2.0

        # 非负约束
        reconstructed = np.maximum(reconstructed, 0)

        return reconstructed

    def _svd_fallback(self, matrix: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        SVD fallback: 当 tensorly 不可用或 NCP 失败时

        fit_score = 100 * (1 - residual / total_ss)
        """
        n = matrix.shape[0]
        rank = self.config.rank if self.config.rank > 0 else min(n // 10, 20)
        rank = max(rank, 3)

        # 对称化
        M = (matrix + matrix.T) / 2.0

        # 截断 SVD
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        U_r = U[:, :rank]
        S_r = S[:rank]
        Vt_r = Vt[:rank, :]

        reconstructed = U_r @ np.diag(S_r) @ Vt_r
        reconstructed = np.maximum(reconstructed, 0)
        reconstructed = (reconstructed + reconstructed.T) / 2.0

        # 真实 fit_score
        fit_score = self._compute_fit_score_from_matrices(matrix, reconstructed)

        logger.info(f"SVD fallback: rank={rank}, fit_score={fit_score:.1f}%")
        return reconstructed, fit_score

    def _compute_fit_score(self, tensor: np.ndarray,
                           reconstructed: np.ndarray) -> float:
        """计算 CP 分解的 fit percentage"""
        # 使用平均切片
        mean_slice = tensor.mean(axis=2) if tensor.ndim == 3 else tensor
        return self._compute_fit_score_from_matrices(mean_slice, reconstructed)

    @staticmethod
    def _compute_fit_score_from_matrices(original: np.ndarray,
                                          reconstructed: np.ndarray) -> float:
        """
        计算重建质量 fit_score

        fit_score = 100 * (1 - ||X - X_hat||²_F / ||X||²_F)
        """
        residual = np.linalg.norm(original - reconstructed, 'fro') ** 2
        total_ss = np.linalg.norm(original, 'fro') ** 2

        if total_ss == 0:
            return 0.0

        fit_score = 100.0 * (1.0 - residual / total_ss)
        return max(0.0, min(100.0, fit_score))

    def _quality_gated_super_resolution(
        self,
        matrix: np.ndarray,
        current_resolution: int,
        tad_mask: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        质量门控超分辨率

        SR 分辨率对齐到当前分辨率的整数除数:
        fit<60%: 禁用 SR, 保持原始分辨率
        60%<=fit<80%: 降级到半尺度
        fit>=80%: 允许完整目标分辨率
        内存保护 — 限制最大安全尺寸。
        """
        n = matrix.shape[0]
        fit = self.last_fit_score

        # 解析目标分辨率
        target_res = self.config.target_res

        # 计算支持的 SR 分辨率 (整数除数)
        supported_resolutions = self._get_supported_sr_resolutions(current_resolution)

        # 根据 fit_score 选择实际 SR 分辨率
        if fit < self.config.min_sr_fit_score:
            actual_res = current_resolution
            logger.info(f"SR disabled: fit_score={fit:.1f}% < {self.config.min_sr_fit_score}")
        elif fit < self.config.high_conf_sr_fit_score:
            # 降级到半尺度
            half_res = current_resolution // 2
            actual_res = self._snap_to_supported(half_res, supported_resolutions)
            logger.info(f"SR half-scale: {current_resolution} -> {actual_res}")
        else:
            actual_res = self._snap_to_supported(target_res, supported_resolutions)
            logger.info(f"SR full-scale: {current_resolution} -> {actual_res}")

        if n < self.config.small_matrix_full_sr_min_bins and actual_res < current_resolution // 2:
            half_res = current_resolution // 2
            actual_res = self._snap_to_supported(half_res, supported_resolutions)
            logger.info(
                f"SR small-matrix guard: n={n} < {self.config.small_matrix_full_sr_min_bins}, "
                f"capped to {actual_res}"
            )

        # 内存保护
        max_safe_size = 5000
        sr_scale = current_resolution / actual_res if actual_res < current_resolution else 1
        sr_n = int(n * sr_scale)
        if sr_n > max_safe_size:
            # 降级到安全分辨率
            safe_scale = max_safe_size / n
            safe_res = int(current_resolution / safe_scale)
            actual_res = self._snap_to_supported(safe_res, supported_resolutions)
            logger.warning(f"SR memory protection: {sr_n}x{sr_n} > {max_safe_size}, "
                           f"downgraded to {actual_res}")

        sr_scale = current_resolution / actual_res if actual_res < current_resolution else 1.0
        quality = {"r_squared": 1.0, "snr_db": 100.0}

        if actual_res < current_resolution:
            candidate_resolutions = [actual_res]
            candidate_resolutions.extend(
                res for res in supported_resolutions
                if actual_res < res < current_resolution and res not in candidate_resolutions
            )
            candidate_resolutions.append(current_resolution)

            sr_matrix = matrix.copy()
            selected_res = current_resolution
            for candidate_res in candidate_resolutions:
                if candidate_res >= current_resolution:
                    candidate_matrix = matrix.copy()
                    candidate_quality = {"r_squared": 1.0, "snr_db": 100.0}
                else:
                    candidate_scale = current_resolution / candidate_res
                    candidate_matrix = self._apply_super_resolution(matrix, candidate_scale, tad_mask)
                    candidate_quality = self.compute_sr_quality(candidate_matrix, matrix)

                if (
                    candidate_quality["r_squared"] >= self.config.min_sr_r2
                    and candidate_quality["snr_db"] >= self.config.min_sr_snr_db
                ):
                    sr_matrix = candidate_matrix
                    quality = candidate_quality
                    selected_res = candidate_res
                    break

                sr_matrix = candidate_matrix
                quality = candidate_quality
                selected_res = candidate_res

            actual_res = selected_res
        else:
            sr_matrix = matrix.copy()

        return {
            "matrix": sr_matrix,
            "resolution": actual_res,
            "quality": quality,
        }

    @staticmethod
    def _get_supported_sr_resolutions(current_resolution: int) -> list:
        """
        获取当前分辨率支持的 SR 分辨率列表

        SR 分辨率对齐到整数除数
        例如 10kb -> [5kb, 2kb, 1kb]
        """
        supported = []
        for divisor in [2, 5, 10]:
            res = current_resolution // divisor
            if current_resolution % divisor == 0 and res > 0:
                supported.append(res)
        supported.sort(reverse=True)
        return supported

    @staticmethod
    def _snap_to_supported(target: int, supported: list) -> int:
        """将目标分辨率对齐到最近的支持分辨率"""
        if not supported:
            return target
        for res in supported:
            if res >= target:
                return res
        return supported[-1]

    def _apply_super_resolution(self, matrix: np.ndarray, scale: float,
                                 tad_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        执行超分辨率重建

        1. 双线性插值上采样
        2. 结构保持增强
        3. 低分辨率一致性修正
        4. TAD mask 约束
        """
        n = matrix.shape[0]
        sr_n = int(n * scale)

        # 双线性插值
        sr_matrix = self._bilinear_interpolation(matrix, sr_n)

        # 结构保持增强
        sr_matrix = self._apply_structure_preserving_sharpening(sr_matrix)

        # 低分辨率一致性修正
        sr_matrix = self._enforce_low_resolution_consistency(sr_matrix, matrix, scale)

        # TAD mask 约束
        if tad_mask is not None:
            sr_tad_mask = self._bilinear_interpolation(tad_mask, sr_n)
            sr_matrix *= sr_tad_mask

        # 对称化
        sr_matrix = (sr_matrix + sr_matrix.T) / 2.0
        sr_matrix = np.maximum(sr_matrix, 0)

        return sr_matrix

    @staticmethod
    def _bilinear_interpolation(matrix: np.ndarray, target_size: int) -> np.ndarray:
        """
        双线性插值上采样 (经过优化)

        使用 scipy.ndimage.zoom 进行上采样
        """
        from scipy.ndimage import zoom
        
        n = matrix.shape[0]
        if n == target_size:
            return matrix.copy()
            
        scale = target_size / n
        
        # 使用 scipy 的高质量插值
        try:
            result = zoom(matrix, zoom=scale, order=1, mode='constant', cval=0.0)
            
            # zoom 可能会产生微小的尺寸偏差，强制裁剪/填充到 target_size
            if result.shape[0] != target_size:
                final = np.zeros((target_size, target_size), dtype=np.float64)
                si = min(result.shape[0], target_size)
                sj = min(result.shape[1], target_size)
                final[:si, :sj] = result[:si, :sj]
                return final
            return result
        except Exception as e:
            logger.warning(f"SciPy zoom failed: {e}, using basic resize")
            # 极简向量化实现 (无外部依赖 fallback)
            y, x = np.indices((target_size, target_size))
            src_i = y * (n - 1) / (target_size - 1)
            src_j = x * (n - 1) / (target_size - 1)
            
            i0 = src_i.astype(int)
            j0 = src_j.astype(int)
            i1 = np.minimum(i0 + 1, n - 1)
            j1 = np.minimum(j0 + 1, n - 1)
            
            di = src_i - i0
            dj = src_j - j0
            
            w00 = (1 - di) * (1 - dj)
            w10 = di * (1 - dj)
            w01 = (1 - di) * dj
            w11 = di * dj
            
            result = (matrix[i0, j0] * w00 +
                     matrix[i1, j0] * w10 +
                     matrix[i0, j1] * w01 +
                     matrix[i1, j1] * w11)
            return result

    @staticmethod
    def _apply_structure_preserving_sharpening(matrix: np.ndarray) -> np.ndarray:
        """
        结构保持增强: 轻量级局部对比度锐化

        在插值后增强局部对比度, 保持结构边缘
        """
        from scipy.ndimage import uniform_filter

        n = matrix.shape[0]
        if n < 10:
            return matrix

        # 局部均值
        local_mean = uniform_filter(matrix, size=3)

        # 局部对比度增强
        alpha = 0.3  # 增强系数
        enhanced = matrix + alpha * (matrix - local_mean)

        # 保持非负
        enhanced = np.maximum(enhanced, 0)

        return enhanced

    @staticmethod
    def _enforce_low_resolution_consistency(sr_matrix: np.ndarray,
                                             lr_matrix: np.ndarray,
                                             scale: float) -> np.ndarray:
        """
        低分辨率一致性修正: 确保每个 SR block 聚合回原始低分辨率值

        block-mean correction。
        """
        n_lr = lr_matrix.shape[0]
        n_sr = sr_matrix.shape[0]
        block_size = n_sr // n_lr

        if block_size < 1:
            return sr_matrix

        result = sr_matrix.copy()
        for i in range(n_lr):
            for j in range(n_lr):
                si = i * block_size
                sj = j * block_size
                ei = min(si + block_size, n_sr)
                ej = min(sj + block_size, n_sr)

                block = result[si:ei, sj:ej]
                block_mean = block.mean()

                if block_mean > 0:
                    # 修正: 缩放使 block 均值 = 原始值
                    correction = lr_matrix[i, j] / block_mean
                    result[si:ei, sj:ej] = block * correction

        return result

    def compute_sr_quality(self, sr_matrix: np.ndarray,
                           lr_matrix: np.ndarray) -> Dict:
        """
        计算 SR 质量指标

        通过 block re-aggregation 计算 R² 和 SNR
        """
        n_lr = lr_matrix.shape[0]
        n_sr = sr_matrix.shape[0]
        block_size = n_sr // n_lr

        if block_size < 1:
            return {"r_squared": 0.0, "snr_db": 0.0}

        # Block re-aggregation
        re_agg = np.zeros((n_lr, n_lr), dtype=np.float64)
        for i in range(n_lr):
            for j in range(n_lr):
                si = i * block_size
                sj = j * block_size
                ei = min(si + block_size, n_sr)
                ej = min(sj + block_size, n_sr)
                re_agg[i, j] = sr_matrix[si:ei, sj:ej].mean()

        # R²
        ss_res = np.sum((lr_matrix - re_agg) ** 2)
        ss_tot = np.sum((lr_matrix - lr_matrix.mean()) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        # SNR
        signal_power = np.mean(lr_matrix ** 2)
        noise_power = np.mean((lr_matrix - re_agg) ** 2)
        snr_db = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else 100.0

        return {"r_squared": r_squared, "snr_db": snr_db}

    @staticmethod
    def _randomized_range_finder(A, rank, n_oversamples, n_iter, seed=42):
        """Randomized range finder for low-rank approximation (Halko et al. 2011)"""
        import numpy as np
        m, n = A.shape
        r = min(rank + n_oversamples, min(m, n))
        rng = np.random.RandomState(seed)
        Omega = rng.randn(n, r)
        Y = A @ Omega
        for _ in range(n_iter):
            Y = A.T @ Y
            Y, _ = np.linalg.qr(Y)
            Y = A @ Y
        Q, _ = np.linalg.qr(Y)
        return Q[:, :rank]

    def _randomized_tucker_decomposition(self, tensor):
        """Randomized Tucker decomposition (D-Tucker) - avoids OOM on large tensors"""
        import numpy as np
        n1, n2, n3 = tensor.shape
        n = n1
        rank = self.config.rank if self.config.rank > 0 else min(n // 10, 20)
        rank = max(rank, 3)
        r1 = min(rank, n1)
        r2 = min(rank, n2) 
        r3 = min(rank, n3)
        seed = self.config.seed
        logger.info("Randomized Tucker: shape=%s, ranks=(%d,%d,%d)", tensor.shape, r1, r2, r3)
        try:
            unfold1 = tensor.reshape(n1, n2 * n3)
            Q1 = TensorEngine._randomized_range_finder(unfold1, r1, n_oversamples=self.config.n_oversamples, n_iter=self.config.n_power_iterations, seed=seed)
            unfold2 = tensor.transpose(1, 0, 2).reshape(n2, n1 * n3)
            Q2 = TensorEngine._randomized_range_finder(unfold2, r2, n_oversamples=self.config.n_oversamples, n_iter=self.config.n_power_iterations, seed=seed+1)
            unfold3 = tensor.transpose(2, 0, 1).reshape(n3, n1 * n2)
            Q3 = TensorEngine._randomized_range_finder(unfold3, r3, n_oversamples=self.config.n_oversamples, n_iter=self.config.n_power_iterations, seed=seed+2)
            core = tensor.copy()
            core = np.tensordot(Q1.T, core, axes=([1], [0]))
            core = np.tensordot(Q2.T, core, axes=([1], [1]))
            core = np.tensordot(Q3.T, core, axes=([1], [2]))
            core = core.transpose(1, 2, 0)  # (r3,r1,r2) -> (r1,r2,r3)
            recon = core.copy()
            recon = np.tensordot(Q1, recon, axes=([1], [0]))
            recon = np.tensordot(Q2, recon, axes=([1], [1]))
            recon = np.tensordot(Q3, recon, axes=([1], [2]))
            recon = recon.transpose(1, 2, 0)  # (r3,n1,n2) -> (n1,n2,n3)
            reconstructed = recon.mean(axis=2)
            reconstructed = (reconstructed + reconstructed.T) / 2.0
            reconstructed = np.maximum(reconstructed, 0)
            fit_score = self._compute_fit_score(tensor, reconstructed)
            logger.info("Randomized Tucker: fit_score=%.1f%%", fit_score)
        except Exception as e:
            logger.warning("Randomized Tucker failed: %s, falling back to SVD", e)
            mean_slice = tensor.mean(axis=2)
            reconstructed, fit_score = self._svd_fallback(mean_slice)
        return reconstructed, fit_score


    def _tucker_decomposition(self, tensor: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Tucker 分解（文档核心数学创新点）

        X ≈ G ×₁ A ×₂ B ×₃ C
        其中 G 为核心张量，A/B/C 为各维度因子矩阵
        """
        n = tensor.shape[0]

        rank = self.config.rank if self.config.rank > 0 else min(n // 10, 20)
        rank = max(rank, 3)

        ranks = [rank, rank, min(self.config.n_replicas, rank)]

        tensor_f64 = tl.tensor(tensor.astype(np.float64))

        try:
            # Tucker 分解：尝试兼容不同的 tensorly 版本
            try:
                core, factors = tucker(tensor_f64, ranks=ranks,
                                       n_iter_max=100, random_state=self.config.seed, verbose=False)
            except TypeError:
                # 旧版本 tensorly 使用 rank 参数而不是 ranks
                core, factors = tucker(tensor_f64, rank=ranks[0],
                                       n_iter_max=100, random_state=self.config.seed, verbose=False)
            logger.info(f"Tucker decomposition: ranks={ranks}")

            # 重建张量
            reconstructed_tensor = tl.tucker_to_tensor((core, factors))
            # 转换为 numpy
            reconstructed_np = reconstructed_tensor.numpy() if hasattr(reconstructed_tensor, 'numpy') else np.array(reconstructed_tensor)
            # 使用平均切片
            reconstructed = reconstructed_np.mean(axis=2)

            # 对称化和非负
            reconstructed = (reconstructed + reconstructed.T) / 2.0
            reconstructed = np.maximum(reconstructed, 0)

            fit_score = self._compute_fit_score(tensor, reconstructed)
        except Exception as e:
            logger.warning(f"Tucker decomposition failed: {e}, falling back to SVD")
            mean_slice = tensor.mean(axis=2)
            reconstructed, fit_score = self._svd_fallback(mean_slice)

        return reconstructed, fit_score

    def _robust_tensor_pca(self, tensor: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Robust Tensor PCA（文档核心数学创新点）

        X = L + S + ε
        其中 L 为低秩成分，S 为稀疏异常值，ε 为噪声

        使用 IALM（交替方向法）实现（切片式处理确保稳定性）
        """
        n = tensor.shape[0]
        mean_slice = tensor.mean(axis=2)

        # 对均值切片应用 Robust PCA
        try:
            # 1. 首先使用截断 SVD 得到初始低秩估计
            rank = self.config.rank if self.config.rank > 0 else min(n // 10, 20)
            rank = max(rank, 3)

            M = (mean_slice + mean_slice.T) / 2.0
            U, S, Vt = np.linalg.svd(M, full_matrices=False)
            U_r = U[:, :rank]
            S_r = S[:rank]
            Vt_r = Vt[:rank, :]

            # 初始低秩估计
            L = U_r @ np.diag(S_r) @ Vt_r

            # 2. IALM 迭代
            lambda_ = self.config.robust_pca_lambda / np.sqrt(max(n, n))
            mu = 1.25 / np.linalg.norm(M, 1)
            max_iter = self.config.robust_pca_max_iter

            S = np.zeros_like(M)
            Y = np.zeros_like(M)

            for k in range(max_iter):
                # L 更新 (SVD 软阈值)
                raw_L = M - S + Y / mu
                U_l, S_l, Vt_l = np.linalg.svd(raw_L, full_matrices=False)
                soft_S = np.maximum(S_l - 1/mu, 0)
                L = U_l @ np.diag(soft_S) @ Vt_l

                # S 更新 (L1 软阈值)
                raw_S = M - L + Y / mu
                S = np.sign(raw_S) * np.maximum(np.abs(raw_S) - lambda_/mu, 0)

                # Y 更新
                Y = Y + mu * (M - L - S)

                # 收敛检查
                if np.linalg.norm(M - L - S, 'fro') / np.linalg.norm(M, 'fro') < 1e-6:
                    break

            logger.info(f"Robust Tensor PCA: converged in {k+1} iterations")

            # 3. 使用低秩成分 L 作为重建结果
            reconstructed = L
            reconstructed = (reconstructed + reconstructed.T) / 2.0
            reconstructed = np.maximum(reconstructed, 0)

            fit_score = self._compute_fit_score_from_matrices(mean_slice, reconstructed)
        except Exception as e:
            logger.warning(f"Robust Tensor PCA failed: {e}, falling back to SVD")
            reconstructed, fit_score = self._svd_fallback(mean_slice)

        return reconstructed, fit_score
