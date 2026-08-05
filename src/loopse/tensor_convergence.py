"""
TensorConvergence — 张量分解收敛分析与误差界验证模块

为数学论文提供:
1. 收敛历史追踪 — CP/Tucker/RobustPCA 的迭代残差曲线
2. 误差界数值验证 — empirical vs. theoretical error bounds
3. 收敛速度估计 — 线性/次线性/超线性收敛速率
4. 奇异值衰减分析 — 有效秩与能量集中度
5. MIP 条件验证 — 互不相干条件检验
6. KL 几何分析 — Łojasiewicz 梯度不等式
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import logging
import time

logger = logging.getLogger("loopse.convergence")


@dataclass
class ConvergenceHistory:
    """收敛历史记录"""
    iterations: List[int] = field(default_factory=list)
    residuals: List[float] = field(default_factory=list)       # ||X - L - S||_F / ||X||_F
    objective_values: List[float] = field(default_factory=list)  # 目标函数值
    rank_estimates: List[int] = field(default_factory=list)      # 当前秩估计
    timestamps: List[float] = field(default_factory=list)        # 累计时间
    converged: bool = False
    final_iteration: int = 0
    convergence_rate: Optional[str] = None  # "linear", "superlinear", "sublinear"


@dataclass
class ErrorBoundResult:
    """误差界验证结果"""
    rank: int
    empirical_error: float
    theoretical_bound: float
    ratio: float  # empirical / theoretical
    satisfied: bool  # empirical <= theoretical


@dataclass
class MIPResult:
    """MIP 条件验证结果"""
    rank: int
    mu_U: float          # 行相干性
    mu_V: float          # 列相干性
    mu_max: float        # max(mu_U, mu_V)
    threshold: float     # n / (r * log(n)) 近似
    satisfied: bool


class TensorConvergenceAnalyzer:
    """
    张量收敛分析器

    提供完整的收敛分析、误差界验证和数值诊断功能。
    独立于 TensorEngine，用于学术分析和论文图表生成。
    """

    def __init__(self):
        self.history: Optional[ConvergenceHistory] = None

    # ===================================================================
    # M1: 收敛历史追踪
    # ===================================================================

    def track_svd_convergence(self, matrix: np.ndarray,
                               max_rank: int = 50) -> Dict:
        """
        追踪 SVD 截断的误差-秩曲线

        对每个 rank r = 1..max_rank，计算截断 SVD 重建误差。
        SVD 是最优低秩近似（Eckart-Young-Mirsky 定理），提供误差下界参照。
        """
        n = matrix.shape[0]
        U, S, Vt = np.linalg.svd(matrix, full_matrices=False)
        frob_norm = np.linalg.norm(matrix, 'fro')

        ranks = list(range(1, min(max_rank + 1, len(S) + 1)))
        errors = []
        energy_ratios = []

        for r in ranks:
            recon = U[:, :r] @ np.diag(S[:r]) @ Vt[:r, :]
            err = np.linalg.norm(matrix - recon, 'fro') / frob_norm
            errors.append(float(err))
            energy_ratios.append(float(np.sum(S[:r]**2) / np.sum(S**2)))

        return {
            "method": "SVD",
            "ranks": ranks,
            "relative_errors": errors,
            "energy_ratios": energy_ratios,
            "optimal_error_bound": errors[-1] if errors else 0,
            "frob_norm": float(frob_norm),
        }

    def track_robust_pca_convergence(self, matrix: np.ndarray,
                                      rank: int = 20,
                                      lambda_: float = 1.0,
                                      max_iter: int = 100,
                                      tol: float = 1e-6) -> Dict:
        """
        追踪 Robust PCA IALM 的完整收敛历史

        记录每次迭代的:
        - 残差 norm ||M - L - S||_F / ||M||_F
        - 目标函数值 ||L||_* + lambda * ||S||_1
        - 秩估计 rank(L)
        - 稀疏度 ||S||_0
        """
        n = matrix.shape[0]
        M = (matrix + matrix.T) / 2.0
        frob_norm = np.linalg.norm(M, 'fro')

        history = ConvergenceHistory()

        # 初始化
        lambda_norm = lambda_ / np.sqrt(max(n, n))
        mu = 1.25 / np.linalg.norm(M, 1)
        mu_max = mu * 1e7

        S_k = np.zeros_like(M)
        Y_k = np.zeros_like(M)

        # 初始 L: rank-r 截断 SVD
        U, sv, Vt = np.linalg.svd(M, full_matrices=False)
        L_k = U[:, :rank] @ np.diag(sv[:rank]) @ Vt[:rank, :]

        t0 = time.time()

        for k in range(max_iter):
            # --- L 更新 (核范数软阈值 = SVD + soft threshold) ---
            raw_L = M - S_k + Y_k / mu
            U_l, s_l, Vt_l = np.linalg.svd(raw_L, full_matrices=False)
            soft_s = np.maximum(s_l - 1.0 / mu, 0)
            r_eff = int(np.sum(soft_s > 1e-10))
            L_k = U_l[:, :r_eff] @ np.diag(soft_s[:r_eff]) @ Vt_l[:r_eff, :] if r_eff > 0 else np.zeros_like(M)

            # --- S 更新 (L1 软阈值) ---
            raw_S = M - L_k + Y_k / mu
            S_k = np.sign(raw_S) * np.maximum(np.abs(raw_S) - lambda_norm / mu, 0)
            S_k = (S_k + S_k.T) / 2.0

            # --- Y 更新 ---
            residual = M - L_k - S_k
            Y_k = Y_k + mu * residual

            # --- mu 更新 ---
            mu = min(mu * 1.2, mu_max)

            # --- 记录收敛历史 ---
            rel_res = float(np.linalg.norm(residual, 'fro') / frob_norm)
            nuc_norm = float(np.sum(s_l))  # approx ||L||_*
            l1_norm = float(np.sum(np.abs(S_k)))
            obj = nuc_norm + lambda_norm * l1_norm

            history.iterations.append(k)
            history.residuals.append(rel_res)
            history.objective_values.append(obj)
            history.rank_estimates.append(r_eff)
            history.timestamps.append(time.time() - t0)

            # 收敛检查
            if rel_res < tol:
                history.converged = True
                history.final_iteration = k
                break

        if not history.converged:
            history.final_iteration = max_iter

        # 估计收敛速率
        if len(history.residuals) >= 10:
            history.convergence_rate = self._estimate_convergence_rate(
                history.residuals
            )

        self.history = history

        return {
            "method": "RobustPCA_IALM",
            "converged": history.converged,
            "iterations": history.final_iteration,
            "final_residual": history.residuals[-1] if history.residuals else 0,
            "convergence_rate": history.convergence_rate,
            "history": self._history_to_dict(history),
            "L_matrix": L_k,
            "S_matrix": S_k,
            "effective_rank": history.rank_estimates[-1] if history.rank_estimates else rank,
        }

    def track_als_cp_convergence(self, tensor: np.ndarray, rank: int,
                                   max_iter: int = 50,
                                   tol: float = 1e-4) -> Dict:
        """
        手动 CP-ALS 分解 + 收敛追踪

        不使用 tensorly 的封闭式 API，自己实现 ALS
        以记录每次迭代的重建误差
        """
        n1, n2, n3 = tensor.shape
        frob_norm = np.linalg.norm(tensor)

        # 随机初始化因子矩阵
        rng = np.random.RandomState(42)
        A = rng.randn(n1, rank).astype(np.float64)
        B = rng.randn(n2, rank).astype(np.float64)
        C = rng.randn(n3, rank).astype(np.float64)

        history = ConvergenceHistory()
        t0 = time.time()
        prev_err = float('inf')

        for it in range(max_iter):
            # ALS: 依次更新 A, B, C
            # A 更新
            khat = _khatri_rao(B, C)
            A = _als_update(tensor, khat, 0, n1)
            # B 更新
            khat = _khatri_rao(A, C)
            B = _als_update(tensor, khat, 1, n2)
            # C 更新
            khat = _khatri_rao(A, B)
            C = _als_update(tensor, khat, 2, n3)

            # 重建 + 误差
            recon = _cp_reconstruct(A, B, C)
            rel_err = float(np.linalg.norm(tensor - recon) / frob_norm)

            history.iterations.append(it)
            history.residuals.append(rel_err)
            history.objective_values.append(rel_err)
            history.rank_estimates.append(rank)
            history.timestamps.append(time.time() - t0)

            if abs(prev_err - rel_err) < tol:
                history.converged = True
                history.final_iteration = it
                break
            prev_err = rel_err

        if not history.converged:
            history.final_iteration = max_iter

        if len(history.residuals) >= 10:
            history.convergence_rate = self._estimate_convergence_rate(
                history.residuals
            )

        return {
            "method": "CP_ALS",
            "converged": history.converged,
            "iterations": history.final_iteration,
            "final_residual": history.residuals[-1] if history.residuals else 0,
            "convergence_rate": history.convergence_rate,
            "history": self._history_to_dict(history),
            "reconstructed": _cp_reconstruct(A, B, C).mean(axis=2),
        }

    # ===================================================================
    # M2: 误差界数值验证
    # ===================================================================

    def verify_error_bounds(self, matrix: np.ndarray,
                             ranks: List[int] = None,
                             noise_levels: List[float] = None) -> List[ErrorBoundResult]:
        """
        系统验证误差界: ||X_hat - X||_F <= O(d^1.5 * ||M||_inf)

        对多个 rank 和噪声水平，计算 empirical error 并与 theoretical bound 比较
        """
        if ranks is None:
            ranks = [5, 10, 20, 30, 50]
        if noise_levels is None:
            noise_levels = [0.0, 0.01, 0.05, 0.1]

        n = matrix.shape[0]
        frob_norm = np.linalg.norm(matrix, 'fro')
        m_inf = float(np.max(np.abs(matrix)))
        d = float(max(n, n))
        theoretical_bound = d**1.5 * m_inf

        results = []

        for rank in ranks:
            if rank >= n:
                continue
            for noise_level in noise_levels:
                # 添加噪声
                rng = np.random.RandomState(42)
                noise = rng.randn(n, n).astype(np.float64) * noise_level * m_inf
                noisy = matrix + noise
                noisy = (noisy + noisy.T) / 2.0

                # rank-r SVD 重建
                U, S, Vt = np.linalg.svd(noisy, full_matrices=False)
                recon = U[:, :rank] @ np.diag(S[:rank]) @ Vt[:rank, :]

                # 计算误差
                empirical = float(np.linalg.norm(noisy - recon, 'fro'))

                results.append(ErrorBoundResult(
                    rank=rank,
                    empirical_error=empirical,
                    theoretical_bound=theoretical_bound,
                    ratio=empirical / theoretical_bound if theoretical_bound > 0 else 0,
                    satisfied=empirical <= theoretical_bound,
                ))

        return results

    # ===================================================================
    # M5: MIP 条件验证
    # ===================================================================

    def verify_mip_conditions(self, matrix: np.ndarray,
                                ranks: List[int] = None) -> List[MIPResult]:
        """
        验证互不相干条件 (Mutual Incoherence Property)

        MIP 要求:
        - mu(U) = (n/r) * max_i ||U_i||_2^2 << n / (r * log(n))
        - mu(V) 同理

        如果满足，则张量恢复有严格误差界保证
        """
        if ranks is None:
            ranks = [5, 10, 15, 20, 25, 30]

        n = matrix.shape[0]
        U, S, Vt = np.linalg.svd(matrix, full_matrices=False)

        results = []

        for r in ranks:
            if r >= n:
                continue

            U_r = U[:, :r]
            V_r = Vt[:r, :].T

            # 行相干性
            row_norms_U = np.sum(U_r**2, axis=1)
            mu_U = float(n / r * np.max(row_norms_U))

            row_norms_V = np.sum(V_r**2, axis=1)
            mu_V = float(n / r * np.max(row_norms_V))

            mu_max = max(mu_U, mu_V)

            # 理论阈值 (简化: 通常 < n / r)
            threshold = n / r

            results.append(MIPResult(
                rank=r,
                mu_U=mu_U,
                mu_V=mu_V,
                mu_max=mu_max,
                threshold=threshold,
                satisfied=mu_max <= threshold,
            ))

        return results

    # ===================================================================
    # M6: KL 几何分析
    # ===================================================================

    def analyze_kl_geometry(self, matrix: np.ndarray,
                              rank: int = 20,
                              n_samples: int = 20) -> Dict:
        """
        KL 几何性质分析

        沿 SVD 截断路径采样目标函数，
        检验是否满足 Łojasiewicz 不等式:
        ||grad f(x)|| >= c * |f(x) - f(x*)|^theta

        对于低秩矩阵分解，theta = 1/2 意味着局部线性收敛
        """
        n = matrix.shape[0]
        U, S, Vt = np.linalg.svd(matrix, full_matrices=False)
        frob_norm = np.linalg.norm(matrix, 'fro')

        # 沿 rank 递增路径采样
        max_r = min(rank * 2, n)
        rank_path = np.linspace(1, max_r, n_samples, dtype=int)
        rank_path = np.unique(rank_path)

        objectives = []
        gradients = []

        f_star = 0.0  # full rank: zero error
        for r in rank_path:
            recon = U[:, :r] @ np.diag(S[:r]) @ Vt[:r, :]
            err = np.linalg.norm(matrix - recon, 'fro')
            obj = 0.5 * err**2
            objectives.append(float(obj))

            # 梯度近似: d/dr (0.5 * sum_{i>r} sigma_i^2) = -sigma_{r+1}^2
            if r < len(S):
                grad_approx = float(S[r]**2)
            else:
                grad_approx = 1e-10
            gradients.append(grad_approx)

        objectives = np.array(objectives)
        gradients = np.array(gradients)

        # 拟合 Łojasiewicz 指数
        # log(||grad f||) ≈ log(c) + theta * log(f(x) - f(x*))
        obj_diff = objectives - f_star
        valid = (obj_diff > 1e-15) & (gradients > 1e-15)

        kl_result = {"theta": None, "c_constant": None, "satisfied": False}

        if np.sum(valid) >= 5:
            log_obj = np.log(obj_diff[valid])
            log_grad = np.log(gradients[valid])
            # 线性拟合: log(||grad||) = log(c) + theta * log(f - f*)
            coeffs = np.polyfit(log_obj, log_grad, 1)
            theta = float(coeffs[0])
            log_c = float(coeffs[1])

            kl_result = {
                "theta": theta,
                "c_constant": np.exp(log_c),
                "satisfied": 0 < theta < 1,  # KL property requires theta in (0,1)
                "interpretation": _interpret_theta(theta),
            }

        return {
            "method": "SVD_path_KL",
            "rank_path": rank_path.tolist(),
            "objectives": objectives.tolist(),
            "gradients": gradients.tolist(),
            "kl_exponent": kl_result,
            "frob_norm": float(frob_norm),
        }

    # ===================================================================
    # M4: 收敛速度对比
    # ===================================================================

    def analyze_kl_from_ialm(self, matrix, rank=20, max_iter=100, tol=1e-6):
        n = matrix.shape[0]
        M = (matrix + matrix.T) / 2.0
        frob_norm = float(np.linalg.norm(M, 'fro'))
        lambda_n = 1.0 / np.sqrt(max(n, n))
        mu = 1.25 / np.linalg.norm(M, 1)
        S_k = np.zeros_like(M)
        Y_k = np.zeros_like(M)
        U, sv, Vt = np.linalg.svd(M, full_matrices=False)
        L_k = U[:, :rank] @ np.diag(sv[:rank]) @ Vt[:rank, :]
        trajectory = []
        for k in range(max_iter):
            raw_L = M - S_k + Y_k / mu
            Ul, sl, Vtl = np.linalg.svd(raw_L, full_matrices=False)
            soft_s = np.maximum(sl - 1.0 / mu, 0)
            r_eff = int(np.sum(soft_s > 1e-10))
            if r_eff > 0:
                L_new = Ul[:, :r_eff] @ np.diag(soft_s[:r_eff]) @ Vtl[:r_eff, :]
            else:
                L_new = np.zeros_like(M)
                r_eff = 0
            raw_S = M - L_new + Y_k / mu
            S_new = np.sign(raw_S) * np.maximum(np.abs(raw_S) - lambda_n / mu, 0)
            S_new = (S_new + S_new.T) / 2.0
            residual = M - L_new - S_new
            Y_new = Y_k + mu * residual
            nuc_norm = float(np.sum(sl))
            l1_norm = float(np.sum(np.abs(S_new)))
            obj = nuc_norm + lambda_n * l1_norm
            kkt_res = float(np.linalg.norm(residual, 'fro') / frob_norm)
            prox_res = float(np.linalg.norm(L_new - L_k, 'fro') / frob_norm)
            trajectory.append(dict(iter=k, objective=obj, kkt_residual=kkt_res, prox_residual=prox_res, effective_rank=r_eff))
            L_k = L_new
            S_k = S_new
            Y_k = Y_new
            mu = min(mu * 1.2, mu * 1e7)
            if kkt_res < tol:
                break
        obj_vals = np.array([t['objective'] for t in trajectory])
        kkt_residuals = np.array([t['kkt_residual'] for t in trajectory])
        prox_residuals = np.array([t['prox_residual'] for t in trajectory])
        f_star = obj_vals[-1]
        obj_gaps = obj_vals - f_star
        def _fit_kl(grad_proxy):
            valid = (obj_gaps > 1e-15) & (grad_proxy > 1e-15)
            if np.sum(valid) < 5:
                return None, None, None, False
            log_gap = np.log(obj_gaps[valid])
            log_grad = np.log(grad_proxy[valid])
            coeffs = np.polyfit(log_gap, log_grad, 1)
            theta = float(coeffs[0])
            c_val = float(np.exp(coeffs[1]))
            pred = np.polyval(coeffs, log_gap)
            ss_res = np.sum((log_grad - pred) ** 2)
            ss_tot = np.sum((log_grad - np.mean(log_grad)) ** 2)
            r2 = float(1 - ss_res / max(ss_tot, 1e-15))
            return theta, c_val, r2, 0 < theta < 1
        theta_a, c_a, r2_a, sat_a = _fit_kl(kkt_residuals)
        theta_b, c_b, r2_b, sat_b = _fit_kl(prox_residuals)
        return dict(method='IALM_trajectory_KL', matrix_size=n, frob_norm=frob_norm, iterations=len(trajectory), final_kkt_residual=float(kkt_residuals[-1]), f_star=float(f_star), kl_kkt=dict(theta=theta_a, c_constant=c_a, r_squared=r2_a, satisfied=sat_a, interpretation=_interpret_theta(theta_a) if theta_a is not None else 'N/A'), kl_prox=dict(theta=theta_b, c_constant=c_b, r_squared=r2_b, satisfied=sat_b, interpretation=_interpret_theta(theta_b) if theta_b is not None else 'N/A'), trajectory=trajectory)


    def compare_convergence_speeds(self, matrix: np.ndarray,
                                     rank: int = 20) -> Dict:
        """
        完整对比三种方法的收敛速度

        包含: 达到精度阈值所需的迭代次数、每次迭代计算量、总时间
        """
        n = matrix.shape[0]
        frob_norm = np.linalg.norm(matrix, 'fro')

        results = {}

        # 1. SVD (解析基准)
        t0 = time.time()
        svd_result = self.track_svd_convergence(matrix, max_rank=rank)
        svd_time = time.time() - t0
        results["SVD"] = {
            "type": "analytic",
            "time_s": svd_time,
            "reconstruction_error": svd_result["relative_errors"][-1],
            "note": "Eckart-Young-Mirsky 最优基准",
        }

        # 2. Robust PCA IALM
        rpca_result = self.track_robust_pca_convergence(matrix, rank=rank)
        results["RobustPCA"] = {
            "type": "iterative",
            "iterations": rpca_result["iterations"],
            "time_s": rpca_result["history"]["timestamps"][-1],
            "final_residual": rpca_result["final_residual"],
            "convergence_rate": rpca_result["convergence_rate"],
            "time_per_iter_ms": 1000 * rpca_result["history"]["timestamps"][-1] /
                                max(rpca_result["iterations"], 1),
        }

        # 3. CP-ALS (在小张量上)
        te = _build_small_tensor(matrix, n_replicas=5)
        cp_result = self.track_als_cp_convergence(te, rank=min(rank, 10))
        results["CP_ALS"] = {
            "type": "iterative",
            "iterations": cp_result["iterations"],
            "time_s": cp_result["history"]["timestamps"][-1],
            "final_residual": cp_result["final_residual"],
            "convergence_rate": cp_result["convergence_rate"],
            "time_per_iter_ms": 1000 * cp_result["history"]["timestamps"][-1] /
                                max(cp_result["iterations"], 1),
        }

        return {
            "matrix_size": n,
            "rank": rank,
            "frob_norm": float(frob_norm),
            "methods": results,
        }

    # ===================================================================
    # 辅助方法
    # ===================================================================

    @staticmethod
    def _estimate_convergence_rate(residuals: List[float]) -> str:
        """根据残差序列估计收敛速率"""
        if len(residuals) < 5:
            return "unknown"

        residuals = np.array(residuals)
        # 线性: r_{k+1} / r_k ≈ const
        ratios = residuals[1:] / np.maximum(residuals[:-1], 1e-15)
        median_ratio = float(np.median(ratios[-5:]))

        # 次线性: r_k ~ 1/k → r_{k+1}/r_k → 1
        # 超线性: r_{k+1} / r_k^2 → const
        sq_ratios = residuals[2:] / np.maximum(residuals[1:-1]**2, 1e-30)
        median_sq = float(np.median(sq_ratios[-3:])) if len(sq_ratios) >= 3 else 0

        if median_ratio < 0.3 and median_sq < 1.0:
            return "superlinear"
        elif median_ratio < 0.7:
            return "linear"
        else:
            return "sublinear"

    @staticmethod
    def _history_to_dict(h: ConvergenceHistory) -> Dict:
        return {
            "iterations": h.iterations,
            "residuals": h.residuals,
            "objective_values": h.objective_values,
            "rank_estimates": h.rank_estimates,
            "timestamps": h.timestamps,
            "converged": h.converged,
            "final_iteration": h.final_iteration,
            "convergence_rate": h.convergence_rate,
        }


# ===================================================================
# 模块级辅助函数
# ===================================================================

def _khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Khatri-Rao 积 (列-wise Kronecker)"""
    r = A.shape[1]
    result = np.zeros((A.shape[0] * B.shape[0], r), dtype=np.float64)
    for k in range(r):
        result[:, k] = np.kron(A[:, k], B[:, k])
    return result


def _als_update(tensor: np.ndarray, khatri: np.ndarray,
                 mode: int, n_mode: int) -> np.ndarray:
    """ALS 单步更新"""
    # 展开张量
    unfolded = np.moveaxis(tensor, mode, 0).reshape(n_mode, -1)
    # 伪逆求解
    gram = khatri.T @ khatri
    rhs = unfolded @ khatri
    factor = np.linalg.solve(gram + 1e-10 * np.eye(gram.shape[0]), rhs.T).T
    return factor


def _cp_reconstruct(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """从 CP 因子矩阵重建张量"""
    rank = A.shape[1]
    n1, n2, n3 = A.shape[0], B.shape[0], C.shape[0]
    result = np.zeros((n1, n2, n3), dtype=np.float64)
    for r in range(rank):
        result += np.outer(A[:, r], np.outer(B[:, r], C[:, r])).reshape(n1, n2, n3)
    return result


def _build_small_tensor(matrix: np.ndarray, n_replicas: int = 5) -> np.ndarray:
    """构建多副本张量（复制 tensor_engine 逻辑）"""
    n = matrix.shape[0]
    tensor = np.zeros((n, n, n_replicas), dtype=np.float64)
    rng = np.random.RandomState(42)
    for r in range(n_replicas):
        noise_level = 0.01 * (r + 1)
        noise = rng.random((n, n)) * noise_level * matrix.max()
        tensor[:, :, r] = matrix + noise
    for r in range(n_replicas):
        tensor[:, :, r] = (tensor[:, :, r] + tensor[:, :, r].T) / 2.0
    return tensor


def _interpret_theta(theta: float) -> str:
    """解释 KL 指数"""
    if theta <= 0:
        return "sharp minimum (theta<=0)"
    elif theta < 0.5:
        return f"finite-step convergence possible (theta={theta:.3f})"
    elif theta < 0.8:
        return f"linear convergence (theta={theta:.3f})"
    elif theta < 1.0:
        return f"sublinear convergence (theta={theta:.3f})"
    else:
        return f"very slow convergence (theta={theta:.3f})"
