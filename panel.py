# Comet Python Panels BETA, full documentation available at:
# https://www.comet.com/docs/v2/guides/comet-ui/experiment-management/visualizations/python-panel/

from collections import defaultdict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from comet_ml import API, ui

api = API()
all_experiments_in_project = api.get_panel_experiments()

df = defaultdict(list)

for experiment in all_experiments_in_project:
    relative_excess_risk = experiment.get_metrics(metric="Relative Excess Risk")
    relative_squared_recovery_error = experiment.get_metrics(
        metric="Relative Squared Recovery Error"
    )

    if len(relative_excess_risk) == 0 or len(relative_squared_recovery_error) == 0:
        continue

    relative_excess_risk = relative_excess_risk[0]["metricValue"]
    relative_squared_recovery_error = relative_squared_recovery_error[0]["metricValue"]
    K_type = experiment.get_parameters_summary("K_type")["valueCurrent"]
    n_triplets = experiment.get_parameters_summary("n_triplets")["valueCurrent"]
    constraint_type = experiment.get_parameters_summary("constraint_type")[
        "valueCurrent"
    ]

    df["K_type"].append(K_type)
    df["n_triplets"].append(n_triplets)
    df["constraint_type"].append(constraint_type)
    df["Relative Excess Risk"].append(relative_excess_risk)
    df["Relative Squared Recovery Error"].append(relative_squared_recovery_error)

df = pd.DataFrame(df)
df["Relative Excess Risk"] = df["Relative Excess Risk"].astype(float)
df["Relative Squared Recovery Error"] = df["Relative Squared Recovery Error"].astype(
    float
)
df.n_triplets = df.n_triplets.astype(int)

fig, axes = plt.subplots(2, 2, figsize=(5, 8))

sns.lineplot(
    x="n_triplets",
    y="Relative Excess Risk",
    data=df[df.K_type == "sparse"],
    errorbar="sd",
    err_style="bars",
    markers=True,
    hue="constraint_type",
    ax=axes[0, 0],
)
axes[0, 0].set_title("Sparse $K$")
axes[0, 0].set_ylabel("Relative Excess Risk")
axes[0, 0].set_xlabel("Number of triplets")

sns.lineplot(
    x="n_triplets",
    y="Relative Squared Recovery Error",
    data=df[df.K_type == "sparse"],
    errorbar="sd",
    err_style="bars",
    markers=True,
    hue="constraint_type",
    ax=axes[0, 1],
)
axes[0, 1].set_title("Sparse $K$")
axes[0, 1].set_ylabel("Relative Squared Recovery Error")
axes[0, 1].set_xlabel("Number of triplets")

sns.lineplot(
    x="n_triplets",
    y="Relative Excess Risk",
    data=df[df.K_type == "dense"],
    errorbar="sd",
    err_style="bars",
    markers=True,
    hue="constraint_type",
    ax=axes[1, 0],
)
axes[1, 0].set_title("Dense $K$")
axes[1, 0].set_ylabel("Relative Excess Risk")
axes[1, 0].set_xlabel("Number of triplets")

sns.lineplot(
    x="n_triplets",
    y="Relative Squared Recovery Error",
    data=df[df.K_type == "dense"],
    errorbar="sd",
    err_style="bars",
    markers=True,
    hue="constraint_type",
    ax=axes[1, 1],
)
axes[1, 1].set_title("Dense $K$")
axes[1, 1].set_ylabel("Relative Squared Recovery Error")
axes[1, 1].set_xlabel("Number of triplets")

fig.tight_layout()


ui.display(fig)
