import pandas as pd
import seaborn as sns
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve


def summarize(df, target, X, T, t, model, cut, num, cat):
    folder = "results/approval/" if target == "approval" else "results/"
    df.drop(columns=["policy_id", "claim_id", "customer_id"], errors="ignore").describe(
        include="all"
    ).T.assign(missing=df.isna().sum(), types=df.dtypes).to_csv(folder + "profile.csv")
    z = df[num + ["customer_age"]]
    low, high = z.quantile(0.25), z.quantile(0.75)
    ((z < low - 1.5 * (high - low)) | (z > high + 1.5 * (high - low))).sum().to_csv(
        folder + "iqr.csv"
    )
    cols = num + ["customer_age", target]
    corr = df[cols].corr()
    sns.heatmap(corr, annot=True, cmap="BrBG", center=0, fmt=".3f")
    plt.tight_layout()
    plt.savefig(folder + "correlation.png")
    groups = {}
    for k in num + cat + ["customer_age", "fuel_type", "segment", "gender"]:
        if k not in df:
            continue
        key = pd.qcut(df[k], 6, duplicates="drop") if k in cols else df[k]
        g = df.groupby(key, observed=True)[target].agg(["mean", "size"])
        groups[k] = [
            list(map(str, g.index)),
            (100 * g["mean"]).round(3).tolist(),
            g["size"].tolist(),
        ]
    imp = permutation_importance(
        model,
        T,
        t,
        scoring="roc_auc" if target == "approval" else "average_precision",
        random_state=42,
        n_repeats=5,
    )
    p = model.predict_proba(T)[:, 1]
    obs, est = calibration_curve(t, p, n_bins=8, strategy="quantile")
    audit = pd.DataFrame({"truth": t, "flag": (p >= cut).astype(int)})
    audit["band"] = pd.cut(
        df.loc[t.index, "customer_age"],
        [-float("inf"), 39, 54, float("inf")],
        labels=["Under 40", "40–54", "55+"],
    )
    rates = audit.groupby("band", observed=True).agg(
        n=("flag", "size"), rate=("truth", "mean"), flag=("flag", "mean")
    )
    for i, k in enumerate(["FPR", "Recall"]):
        rates[k] = audit[audit.truth == i].groupby("band", observed=True).flag.mean()
    return dict(
        n=len(df),
        positive=int(df[target].sum()),
        groups=groups,
        cols=cols,
        corr=corr.values.tolist(),
        importance=dict(zip(X, imp.importances_mean)),
        spread=dict(zip(X, imp.importances_std)),
        sample=X.dropna().iloc[0].to_dict(),
        reference={k: X[k].median() if k in num else X[k].mode()[0] for k in X},
        limits={k: [X[k].min(), X[k].max()] for k in num},
        options={k: sorted(X[k].dropna().unique()) for k in cat},
        calibration=[est.tolist(), obs.tolist()],
        audit=rates.round(4).astype(object).where(rates.notna(), None).to_dict("index"),
    )
