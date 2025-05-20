import hydra
import numpy as np
from comet_ml import Experiment
from omegaconf import DictConfig
from scipy.integrate import quad

from kernel import Kernel
from utils import solve_for_K


def dx_dtheta(theta, a, b):
    return b * np.cos(theta) - (a + b * theta) * np.sin(theta)


def dy_dtheta(theta, a, b):
    return b * np.sin(theta) + (a + b * theta) * np.cos(theta)


def integrand(theta, a, b):
    return np.sqrt(dx_dtheta(theta, a, b) ** 2 + dy_dtheta(theta, a, b) ** 2)


def check_accuracy(triplets, y_true, K_hat):
    y_hat = []
    for i in range(len(triplets)):
        xh, xi, xj = triplets[i]
        dist_diff = (2 * xh - xi - xj).T @ K_hat @ (xj - xi)
        y_t = np.sign(dist_diff)
        y_hat.append(y_t)
    y_hat = np.array(y_hat)
    return (y_hat == y_true).mean()


def is_same_quadrant(x: np.ndarray, y: np.ndarray) -> bool:
    return (np.sign(x[0]) == np.sign(y[0])) and (np.sign(x[1]) == np.sign(y[1]))


def distance(x: np.ndarray, y: np.ndarray, a, b) -> float:
    length, _ = quad(integrand, x, y, args=(a, b))
    return np.abs(length)


def convert_to_cartesian(theta: np.ndarray, a, b) -> np.ndarray:
    r = a + b * theta
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.array([x, y])


def generate_triplets_and_y(
    x: np.ndarray, T: int, rng: np.random.RandomState, deterministic: bool, a, b
):
    y_s = []
    y_deterministic_s = []
    triplet_s = []

    for i in range(T):
        h, i, j = i * 3, i * 3 + 1, i * 3 + 2
        xh, xi, xj = x[h], x[i], x[j]

        dist_diff = distance(xh, xi, a, b) - distance(xh, xj, a, b)
        p_t = 1 / (1 + np.exp(30 * dist_diff))
        y_deterministic = int(np.sign(dist_diff))
        y = -1 if rng.uniform() < p_t else 1

        y_s.append(y)
        y_deterministic_s.append(y_deterministic)
        triplet_s.append(
            [
                convert_to_cartesian(xh, a, b),
                convert_to_cartesian(xi, a, b),
                convert_to_cartesian(xj, a, b),
            ]
        )

    triplet_s = np.array(triplet_s)
    y_s = np.array(y_s)
    y_deterministic_s = np.array(y_deterministic_s)
    print((y_s == y_deterministic_s).astype(int).mean())

    if deterministic:
        return triplet_s.reshape(-1, 3, 2), y_deterministic_s
    else:
        return triplet_s.reshape(-1, 3, 2), y_s


@hydra.main(version_base=None, config_path=".", config_name="config_spiral")
def main(cfg: DictConfig):

    experiment = Experiment(
        api_key="sIW0DaJFOJfKpgOYLBnusxnEw",
        project_name=cfg.project_name,
        workspace="kitkatdafu",
    )
    experiment.log_parameters(cfg)

    seed = cfg.seed
    rng = np.random.default_rng(seed)

    T = cfg.T
    n = 3 * T
    n_folds = cfg.n_folds
    T_val = cfg.T_val
    n_val = 3 * T_val
    kernel = Kernel(cfg.kernel_type, eigen_cutoff=cfg.eigen_cutoff, **cfg.kernel_params)

    theta_max = cfg.theta_max_multiplier * np.pi  # Maximum angle
    a = cfg.a  # Starting radius
    b = cfg.b  # Controls the distance between turn

    x = rng.uniform(0, theta_max, n).reshape(-1, 1)
    x_val_s = [rng.uniform(0, theta_max, n_val).reshape(-1, 1) for _ in range(n_folds)]

    triplet_train, y_train = generate_triplets_and_y(
        x, T, rng, deterministic=False, a=a, b=b
    )
    triplet_val_s, y_val_s = list(
        zip(
            *[
                generate_triplets_and_y(x_val, T_val, rng, deterministic=True, a=a, b=b)
                for x_val in x_val_s
            ]
        )
    )
    phi_train, phi_val_s = kernel.generate_projection_triplets(
        triplet_train, triplet_val_s
    )
    problem, K_hat = solve_for_K(
        p=cfg.eigen_cutoff,
        triplets=phi_train,
        y_true=y_train,
        gamma=cfg.gamma,
        lambda_=cfg.lambda_,
        loss_type=cfg.loss_type,
        constraint_type=cfg.constraint_type,
        solver=cfg.solver,
        verbose=cfg.verbose,
    )
    train_acc = check_accuracy(phi_train, y_train, K_hat)
    test_acc = np.array(
        [
            check_accuracy(phi_val, y_val, K_hat)
            for phi_val, y_val in zip(phi_val_s, y_val_s)
        ]
    )

    time = problem.solver_stats.solve_time
    experiment.log_metric("solve_time", time)
    experiment.log_metric("train_accuracy", train_acc)
    for val_acc in test_acc:
        experiment.log_metric("validation_accuracy", val_acc)

    print(cfg)
    print(
        f"Train accuracy: {train_acc:.3f}; Test accuracy: {test_acc.mean():.3f} +/- {test_acc.std():.3f}"
    )


if __name__ == "__main__":
    main()
