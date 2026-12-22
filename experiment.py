"""Average |Shapley| over many rows and compare with permutation importance."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

SEED = 3


def shapley_rows(f, rows, background, n_orders=60, seed=SEED):
    rng = np.random.default_rng(seed)
    out = np.zeros_like(rows, dtype=float)
    d = rows.shape[1]
    for r, row in enumerate(rows):
        for _ in range(n_orders):
            steps = np.tile(background[rng.integers(len(background))], (d + 1, 1))
            order = rng.permutation(d)
            for i, j in enumerate(order, 1):
                steps[i:, j] = row[j]
            out[r, order] += np.diff(f(steps))
    return out / n_orders


def run():
    data = load_wine(as_frame=True)
    y = (data.target == 0).astype(int)  # class 0 against the rest keeps it readable
    Xtr, Xte, ytr, yte = train_test_split(data.data, y, random_state=SEED, stratify=y)
    model = GradientBoostingClassifier(random_state=SEED).fit(Xtr.values, ytr)
    f = lambda X: model.predict_proba(X)[:, 1]
    local = shapley_rows(f, Xte.values[:30], Xtr.values)
    perm = permutation_importance(model, Xte.values, yte, n_repeats=20, random_state=SEED,
                                  scoring="neg_brier_score")
    table = pd.DataFrame({"feature": Xtr.columns,
                          "mean_abs_shapley": np.abs(local).mean(0),
                          "permutation": perm.importances_mean})
    table = table.sort_values("mean_abs_shapley", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(table.mean_abs_shapley, table.permutation, color="#1f5fa8")
    for _, r in table.head(5).iterrows():
        if r.mean_abs_shapley > 0.01:  # the unused features all sit on the origin
            ax.annotate(r.feature, (r.mean_abs_shapley, r.permutation), fontsize=8, ha="right")
    ax.set_xlabel("mean |Shapley|")
    ax.set_ylabel("permutation importance (Brier)")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
