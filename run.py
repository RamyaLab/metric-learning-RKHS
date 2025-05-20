from time import time

import cvxpy as cp
import hydra
import numpy as np
from comet_ml import Experiment
from omegaconf import DictConfig

from kernel import Kernel
from utils import (
    generate_all_triplets,
    generate_K_star,
    generate_triplets,
    generate_y_from_K,
    generate_y_true,
    relative_excess_risk_fn,
    relative_squared_recovery_error_fn,
)


def check_cfg(cfg: DictConfig):
    assert cfg.n >= cfg.p
    assert cfg.p >= cfg.d
    assert cfg.K_type in ["dense", "sparse"]
    assert cfg.loss_type in ["logistic", "hinge"]
    assert cfg.constraint_type in ["nuc", "l_12"]
    assert cfg.kernel_type in ["linear", "gaussian"]


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig) -> None:
    check_cfg(cfg)

    experiment = Experiment(
        api_key="",
        project_name=cfg.project_name,
        workspace="kitkatdafu",
    )

    experiment.set_name(cfg.experiment_name)

    seed, p, d = cfg.seed, cfg.p, cfg.d
    n, n_triplets = cfg.n, cfg.n_triplets
    n_test, n_triplets_test = cfg.n_test, cfg.n_triplets_test
    K_type, loss_type, constraint_type = cfg.K_type, cfg.loss_type, cfg.constraint_type
    kernel_type, kernel_params = cfg.kernel_type, cfg.kernel_params
    y_deterministic = cfg.y_deterministic
    solver = cfg.solver
    mode = cfg.mode

    rng = np.random.default_rng(seed=seed)
    X = rng.multivariate_normal(np.zeros(p), 1 / p * np.eye(p), size=n)
    X_test_1 = rng.multivariate_normal(np.zeros(p), 1 / p * np.eye(p), size=n_test)
    X_test_2 = rng.multivariate_normal(np.zeros(p), 1 / p * np.eye(p), size=n_test)

    kernel = Kernel(kernel_type, **kernel_params)
    X, X_test_1 = kernel.generate_projection(X, X_test_1)
    X, X_test_2 = kernel.generate_projection(X, X_test_2)

    K_star = generate_K_star(rng, p, d)
    triplets = generate_triplets(rng, n, n_triplets, mode=mode)
    triplets_test_1 = generate_triplets(rng, n_test, n_triplets_test, mode=mode)
    triplets_test_2 = generate_triplets(rng, n_test, n_triplets_test, mode=mode)

    y_trues, dist_diffs = generate_y_true(
        K_star[K_type], X, triplets, rng, deterministic=y_deterministic
    )
    y_true_test_1, dist_diff_test_1 = generate_y_true(
        K_star[K_type], X_test_1, triplets_test_1, rng, deterministic=y_deterministic
    )
    y_true_test_2, dist_diff_test_2 = generate_y_true(
        K_star[K_type], X_test_2, triplets_test_2, rng, deterministic=y_deterministic
    )

    i_indices, j_indices, k_indices = zip(*triplets)
    i_indices, j_indices, k_indices = (
        np.array(i_indices),
        np.array(j_indices),
        np.array(k_indices),
    )
    diff_i_j = X[i_indices] - X[j_indices]
    diff_i_k = X[i_indices] - X[k_indices]

    GAMMA = max(dist_diffs)

    if constraint_type == "nuc":
        LAMBDA = np.linalg.norm(K_star[K_type], ord="nuc")
    elif constraint_type == "l_12":
        LAMBDA = np.sum(np.linalg.norm(K_star[K_type], ord=2, axis=1))
    else:
        raise ValueError(f"Invalid constraint_type: {constraint_type}")

    # begin optimization
    K_hat = cp.Variable((p, p), PSD=True)

    # M_t_K_s = cp.diag(diff_i_j @ K_hat @ diff_i_j.T) - cp.diag(
    #     diff_i_k @ K_hat @ diff_i_k.T
    # )
    M_t_K_s = cp.sum(cp.multiply(K_hat @ diff_i_j.T, diff_i_j.T), axis=0) - cp.sum(
        cp.multiply(K_hat @ diff_i_k.T, diff_i_k.T), axis=0
    )
    if loss_type == "logistic":
        risk = cp.sum(cp.logistic(-1 * cp.multiply(y_trues, M_t_K_s))) / len(triplets)
    elif loss_type == "hinge":
        risk = cp.sum(cp.pos(1 - cp.multiply(y_trues, M_t_K_s))) / len(triplets)
    else:
        raise ValueError(f"Invalid loss_type: {loss_type}")

    # risk = 0
    # M_t_K_s = []
    # for idx, (i, j, k) in enumerate(triplets):
    #     y_true = y_trues[idx]
    #     M_t_K = cp.quad_form(X[i] - X[j], K_hat, assume_PSD=True) - cp.quad_form(
    #         X[i] - X[k], K_hat, assume_PSD=True
    #     )
    #     M_t_K_s.append(M_t_K)

    #     if loss_type == "logistic":
    #         risk += cp.logistic(-y_true * M_t_K)
    #     elif loss_type == "hinge":
    #         risk += cp.maximum(0, 1 - y_true * M_t_K)
    #     else:
    #         raise ValueError(f"Invalid loss_type: {loss_type}")
    # risk /= len(triplets)

    if constraint_type == "nuc":
        constraints = [cp.norm(K_hat, p="nuc") <= LAMBDA]
    elif constraint_type == "l_12":
        constraints = [cp.mixed_norm(K_hat, p=2, q=1) <= LAMBDA]
    else:
        raise ValueError(f"Invalid constraint_type: {constraint_type}")
    constraints.append(cp.max(M_t_K_s) <= GAMMA)

    problem = cp.Problem(cp.Minimize(risk), constraints=constraints)

    tik = time()
    problem.solve(solver=solver, verbose=False)
    tok = time()
    time_elpased = tok - tik
    # end optimization

    if mode == "jain":
        all_triplets = generate_all_triplets(n)

        relative_excess_risk = relative_excess_risk_fn(
            K_hat.value, K_star[K_type], all_triplets, X
        )
        relative_squared_recovery_error = relative_squared_recovery_error_fn(
            K_hat.value, K_star[K_type]
        )

        experiment.log_metric("Relative Excess Risk", relative_excess_risk)
        experiment.log_metric(
            "Relative Squared Recovery Error", relative_squared_recovery_error
        )
    elif mode == "tatli":
        y_hat_train = generate_y_from_K(K_hat.value, X, triplets)
        print((y_hat_train == y_trues).mean())
        y_hat_test_1 = generate_y_from_K(K_hat.value, X_test_1, triplets_test_1)
        y_hat_test_2 = generate_y_from_K(K_hat.value, X_test_2, triplets_test_2)
        print((y_hat_test_1 == y_true_test_1).mean())
        print((y_hat_test_2 == y_true_test_2).mean())
        print(f"time: {time_elpased}")
    else:
        raise ValueError(f"Invalid mode: {mode}")
    experiment.log_metric("Optimization Time", time_elpased)


if __name__ == "__main__":
    main()
