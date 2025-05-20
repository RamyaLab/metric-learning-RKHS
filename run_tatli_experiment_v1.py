import hydra
import numpy as np
from comet_ml import Experiment
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from exputils import *
from kernel import Kernel
from utils import generate_y_from_K_and_triplets, solve_for_K


def split(triplets, y, items, random_state=42):

    np.random.seed(random_state)

    n = len(triplets)
    train_idx = np.random.randint(0, n, int(n * 0.8))
    test_idx = np.random.randint(0, n, int(n * 0.2))

    seen_idx = []
    unseen_idx = []
    for i, test_idx_i in enumerate(test_idx):
        if test_idx_i in train_idx:
            seen_idx.append(i)
        else:
            unseen_idx.append(i)
    seen_idx = np.array(seen_idx)
    unseen_idx = np.array(unseen_idx)

    train_triplets = triplets[train_idx]
    test_triplets = triplets[test_idx]
    train_y = y[train_idx]
    test_y = y[test_idx]

    return (train_triplets, test_triplets, train_y, test_y, seen_idx, unseen_idx)


def run(train_triplets, train_y, phi_train_emb, gamma, lambda_, cfg):
    problem, K_hat = solve_for_K(
        p=phi_train_emb.shape[1],
        triplets=train_triplets,
        y_true=train_y,
        gamma=gamma,
        lambda_=lambda_,
        solver=cfg.solver,
        loss_type=cfg.loss_type,
        constraint_type=cfg.constraint_type,
        verbose=cfg.verbose,
    )

    return problem.solver_stats.solve_time, K_hat


@hydra.main(version_base=None, config_path=".", config_name="config_exp")
def main(cfg: DictConfig):

    experiment = Experiment(
        api_key="",
        project_name=cfg.project_name,
        workspace="kitkatdafu",
    )
    experiment.log_parameters(cfg)

    dataset = cfg.dataset
    gamma = cfg.gamma
    lambda_ = cfg.lambda_
    kernel = Kernel(cfg.kernel_type, cfg.eigen_cutoff, **cfg.kernel_params)

    X_emb = np.load(f"{dataset}/{dataset}_X_emb.npy")
    X_name = np.load(f"{dataset}/{dataset}_X_name.npy")
    name_to_emb = {name: emb for name, emb in zip(X_name, X_emb)}

    triplets = np.load(f"{dataset}/{dataset}_triplets.npy", allow_pickle=True)
    y = np.load(f"{dataset}/{dataset}_ys.npy")
    triplets, y = get_unique_triplets(triplets, y)
    items = get_unique_items(triplets)

    (all_train_triplets, test_triplets, all_train_y, test_y, seen_idx, unseen_idx) = (
        split(triplets, y, items, random_state=42)
    )

    print("number of triplets", len(triplets))
    print("number of items", len(items))
    print()
    print("number of all train triplets", len(all_train_triplets))
    print("number of test triplets", len(test_triplets))

    for i in range(10):

        (train_triplets, val_triplets, train_y, val_y, seen_idx, unseen_idx) = split(
            all_train_triplets, all_train_y, items, i
        )

        print("=" * 80)
        print("reptition", i)
        print("number of train triplets", len(train_triplets))
        print("number of validation triplets", len(val_triplets))

        train_items = get_items_in_triplets(train_triplets)
        val_items = get_items_in_triplets(val_triplets)
        train_emb = np.array([name_to_emb[name] for name in train_items])
        val_emb = np.array([name_to_emb[name] for name in val_items])

        phi_train_emb, phi_val_emb = kernel.generate_projection(train_emb, [val_emb])
        phi_val_emb = phi_val_emb[0]

        train_triplets = get_triplets_emb(train_triplets, train_items, phi_train_emb)
        val_triplets = get_triplets_emb(val_triplets, val_items, phi_val_emb)

        time, K_hat = run(train_triplets, train_y, phi_train_emb, gamma, lambda_, cfg)

        train_y_hat = generate_y_from_K_and_triplets(K_hat, train_triplets)
        train_accuracy = (train_y_hat == train_y).mean()

        val_y_hat = generate_y_from_K_and_triplets(K_hat, val_triplets)
        val_accuracy = (val_y_hat == val_y).mean()

        val_accuracy_with_items = (val_y_hat[seen_idx] == val_y[seen_idx]).mean()
        val_accuracy_without_items = (val_y_hat[unseen_idx] == val_y[unseen_idx]).mean()

        experiment.log_metric("train_solve_times", float(time), step=i)
        experiment.log_metric("train_accuracies", float(train_accuracy), step=i)
        experiment.log_metric("val_accuracies", float(val_accuracy), step=i)
        experiment.log_metric(
            "val_accuracies_with_items", float(val_accuracy_with_items), step=i
        )
        experiment.log_metric(
            "val_accuracies_without_items", float(val_accuracy_without_items), step=i
        )

    train_items = get_items_in_triplets(all_train_triplets)
    test_items = get_items_in_triplets(test_triplets)
    train_emb = np.array([name_to_emb[name] for name in train_items])
    test_emb = np.array([name_to_emb[name] for name in test_items])

    phi_train_emb, phi_test_emb = kernel.generate_projection(train_emb, [test_emb])
    phi_test_emb = phi_test_emb[0]

    all_train_triplets = get_triplets_emb(
        all_train_triplets, train_items, phi_train_emb
    )
    test_triplets = get_triplets_emb(test_triplets, test_items, phi_test_emb)

    time, K_hat = run(
        all_train_triplets, all_train_y, phi_train_emb, gamma, lambda_, cfg
    )

    train_y_hat = generate_y_from_K_and_triplets(K_hat, all_train_triplets)
    train_accuracy = (train_y_hat == all_train_y).mean()

    test_y_hat = generate_y_from_K_and_triplets(K_hat, test_triplets)
    test_accuracy = (test_y_hat == test_y).mean()
    test_accuracy_with_items = (test_y_hat[seen_idx] == test_y[seen_idx]).mean()
    test_accuracy_without_items = (test_y_hat[unseen_idx] == test_y[unseen_idx]).mean()

    experiment.log_metric("final_train_solve_time", time)
    experiment.log_metric("final_train_accuracy", train_accuracy)
    experiment.log_metric("final_test_accuracy", test_accuracy)
    experiment.log_metric("final_test_accuracy_with_items", test_accuracy_with_items)
    experiment.log_metric(
        "final_test_accuracy_without_items", test_accuracy_without_items
    )


if __name__ == "__main__":
    main()
