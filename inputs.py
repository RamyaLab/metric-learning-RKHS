import argparse
from itertools import product


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", nargs="+", default=7, type=int)
    parser.add_argument("--r", nargs="+", default=1, type=int)
    parser.add_argument("--seed", nargs="+", default=0, type=int)
    parser.add_argument("--T", nargs="+", default=10000, type=int)
    parser.add_argument("--T_val", nargs="+", default=10000, type=int)
    parser.add_argument("--kernel_1", nargs="+", default="gaussian", type=str)
    parser.add_argument("--kernel_2", nargs="+", default="gaussian", type=str)
    parser.add_argument("--eigen_cutoff", nargs="+", default=100, type=int)
    parser.add_argument(
        "--loss_type",
        nargs="+",
        default="logistic",
        type=str,
        choices=["logistic", "hinge"],
    )
    parser.add_argument(
        "--constraint_type", nargs="+", default="nuc", type=str, choices=["nuc", "l_12"]
    )
    parser.add_argument("--solver", type=str, default="SCS")
    parser.add_argument("--project_name", type=str, default="test")
    args = parser.parse_args()

    if isinstance(args.d, int):
        args.d = [args.d]
    if isinstance(args.r, int):
        args.p = [args.r]
    if isinstance(args.seed, int):
        args.seed = [args.seed]
    if isinstance(args.T, int):
        args.T = [args.T]
    if isinstance(args.T_val, int):
        args.T_val = [args.T_val]
    if isinstance(args.kernel_1, str):
        args.kernel_1 = [args.kernel_1]
    if isinstance(args.kernel_2, str):
        args.kernel_2 = [args.kernel_2]
    if isinstance(args.eigen_cutoff, int):
        args.eigen_cutoff = [args.eigen_cutoff]
    if isinstance(args.loss_type, str):
        args.loss_type = [args.loss_type]
    if isinstance(args.constraint_type, str):
        args.constraint_type = [args.constraint_type]
    args.solver = [args.solver]
    args.project_name = [args.project_name]

    product_args = product(*args.__dict__.values())
    with open("inputs.inp", "w") as f:
        for arg in product_args:
            for i, (key, val) in enumerate(zip(args.__dict__.keys(), arg)):
                if i != len(args.__dict__) - 1:
                    f.write(f"{key}={val},")
                else:
                    f.write(f"{key}={val}")
            f.write("\n")


if __name__ == "__main__":
    main()
