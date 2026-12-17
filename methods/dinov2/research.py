"""Offline three-way ranking study. Feature extraction never receives references."""

from itertools import combinations
import numpy as np

from .deep import NAMES, joint, standardized


def subsets():
    for size in range(1, 9):
        yield from combinations(range(8), size)


def rank_scores(x, recipe):
    """Apply a frozen rule to [image, candidate, feature] arrays by grid width."""
    from scipy.stats import rankdata

    if "coef" in recipe:
        from scipy.special import expit

        return expit(design(x) @ recipe["coef"] + recipe["offset"])
    indices = recipe["features"]
    v = x[recipe["width"]][:, :, :8]
    if recipe["mode"] == "borda":
        ranks = rankdata(v[..., indices], axis=1)
        return (ranks.mean(-1) - 1) / (v.shape[1] - 1)
    return joint(v, indices)


def design(x):
    """Unitless candidate deviations. No sample, batch, class or generator ID."""
    return np.concatenate([standardized(x[w]) for w in sorted(x)], axis=-1)


def fit_head(x, quality, train, regularization=0.1):
    from sklearn.linear_model import LogisticRegression

    a = design(x)[train]
    q = quality[train]
    y = q == q.max(1, keepdims=True)
    head = LogisticRegression(C=regularization, max_iter=1000)
    head.fit(a.reshape(-1, a.shape[-1]), y.ravel())
    return dict(coef=head.coef_[0].tolist(), offset=float(head.intercept_[0]))


def credit(s, q):
    top = np.isclose(s, s.max(-1, keepdims=True), rtol=0, atol=1e-12)
    w = top / top.sum(-1, keepdims=True)
    return (w * (q == q.max(-1, keepdims=True))).sum(-1), w


def metrics(s, q, composite):
    from scipy.stats import rankdata

    h, weights = credit(s, q)
    i, j = np.triu_indices(3, 1)
    pairs = credit(np.stack([s[:, i], s[:, j]], -1), np.stack([q[:, i], q[:, j]], -1))[0]
    chosen = (q * weights).sum(-1)
    loss = q.max(-1, keepdims=True) - q
    r, t = (rankdata(z, axis=1) - 2 for z in (s, q))
    denom = np.linalg.norm(r, axis=1) * np.linalg.norm(t, axis=1)
    valid = denom > 0
    return dict(
        top1=float(h.mean()),
        pair=float(pairs.mean()),
        dice=float(chosen.mean()),
        regret=float((q.max(1) - chosen).mean()),
        within01=float((weights * (loss <= 0.01 + 1e-12)).sum(1).mean()),
        multi_top1=float(credit(s, composite)[0].mean()),
        rho=float(((r * t).sum(1)[valid] / denom[valid]).mean()) if valid.any() else None,
        ties=int(((weights > 0).sum(1) > 1).sum()),
    )


def study(x, q, composite, groups):
    """Exhaustive exploratory search plus group-held-out selection and a fixed-C head."""
    table = []
    recipes = []
    predictions = []
    for width in sorted(x):
        for mode in ("z", "borda"):
            for indices in subsets():
                recipe = dict(width=width, mode=mode, features=list(indices))
                s = rank_scores(x, recipe)
                name = "+".join(NAMES[i] for i in indices)
                table.append(
                    dict(width=width, mode=mode, dimensions=name, **metrics(s, q, composite))
                )
                predictions.append(s)
                recipes.append(recipe)
    scores = np.stack(predictions)
    correct, w = credit(scores, q)
    selected = (w * q).sum(-1)

    def choose(train):
        # Break equal hit counts by mean chosen Dice, then by fixed enumeration order.
        h = correct[:, train].sum(1).round(8)
        return int(np.argmax(np.where(h == h.max(), selected[:, train].mean(1), -1)))

    full = np.ones(len(q), bool)
    winner = choose(full)
    frozen = dict(
        search=recipes[winner],
        head=fit_head(x, q, full),
        fixed=dict(width=60, mode="z", features=list(range(8))),
    )
    results = dict(
        random=np.zeros_like(q),
        fixed=rank_scores(x, frozen["fixed"]),
        search_dev=scores[winner],
        search_oof=np.empty_like(q),
        head_oof=np.empty_like(q),
    )
    folds = []
    for batch in np.unique(groups):
        test = groups == batch
        ix = choose(~test)
        results["search_oof"][test] = scores[ix, test]
        model = fit_head(x, q, ~test)
        results["head_oof"][test] = rank_scores(x, model)[test]
        folds.append(
            dict(
                batch=str(batch),
                n=int(test.sum()),
                width=table[ix]["width"],
                mode=table[ix]["mode"],
                dimensions=table[ix]["dimensions"],
                **{
                    k: float(credit(v[test], q[test])[0].mean())
                    for k, v in results.items()
                    if k != "search_dev"
                },
            )
        )
    return results, frozen, table, folds


def forest_input(x):
    raw = np.concatenate([x[w] for w in sorted(x)], axis=-1)
    return np.concatenate([raw, standardized(raw), raw - raw.mean(1, keepdims=True)], axis=-1)


def forest(x, q, train):
    from sklearn.ensemble import ExtraTreesClassifier

    a = forest_input(x)[train]
    y = q[train]
    model = ExtraTreesClassifier(
        n_estimators=256, min_samples_leaf=4, max_features="sqrt", n_jobs=1, random_state=725
    )
    model.fit(a.reshape(-1, a.shape[-1]), (y == y.max(1, keepdims=True)).ravel())
    return model


def forest_scores(model, x):
    a = forest_input(x)
    return model.predict_proba(a.reshape(-1, a.shape[-1]))[:, 1].reshape(a.shape[:2])


def validate_forest(x, q, groups):
    out = np.empty_like(q, dtype=float)
    for batch in np.unique(groups):
        held = groups == batch
        out[held] = forest_scores(forest(x, q, ~held), {k: v[held] for k, v in x.items()})
    return out
