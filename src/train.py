"""Run from repository root with python -m src.train."""

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
import sys, json, joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn import metrics as m
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits


def candidates():
    return {
        "Logistic": (LogisticRegression(), "C", [0.01, 1]),
        "Tree": (
            DecisionTreeClassifier(min_samples_leaf=80, random_state=42),
            "max_depth",
            [4, 9],
        ),
        "Forest": (
            RandomForestClassifier(n_estimators=70, random_state=42),
            "min_samples_leaf",
            [20, 120],
        ),
        "Boosting": (
            HistGradientBoostingClassifier(random_state=42, max_iter=65),
            "max_leaf_nodes",
            [7, 20],
        ),
        "MLP": (
            MLPClassifier(random_state=42, early_stopping=True),
            "hidden_layer_sizes",
            [(12,), (32,)],
        ),
        "Linear SVM": (
            CalibratedClassifierCV(LinearSVC(dual=False), cv=3),
            "estimator__C",
            [0.01, 1],
        ),
        "Gaussian NB": (GaussianNB(), "var_smoothing", [0.001, 0.1]),
        "KNN": (KNeighborsClassifier(algorithm="brute"), "n_neighbors", [35, 150]),
    }


def train():
    approval = "--approval" in sys.argv
    target = "approval" if approval else "claim_status"
    if approval:
        df = pd.read_csv("data/raw/insurance_claims_dataset.csv")
        df.columns = df.columns.str.lower()
        assert df.claim_id.is_unique and set(df.claim_status) == {
            "Approved",
            "Rejected",
            "Under Review",
        }
        df = (
            df[df.claim_status != "Under Review"]
            .copy()
            .rename(columns={"age": "customer_age"})
        )
        df[target] = df.claim_status.eq("Approved").astype(int)
        num = ["claim_amount", "premium_amount", "coverage_amount"]
        cat = ["region", "policy_type", "claim_type"]
        a, b = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
                df, groups=df.customer_id
            )
        )
        X, T = df[num + cat].iloc[a], df[num + cat].iloc[b]
        y, t = df[target].iloc[a], df[target].iloc[b]
        assert not set(df.customer_id.iloc[a]) & set(df.customer_id.iloc[b])
        df = df[num + cat + ["customer_age", "customer_id", "gender", target]]
    else:
        df = pd.read_csv("data/raw/Insurance claims data.csv")
        assert set(df[target]) == {0, 1} and df.policy_id.is_unique
        num = ["subscription_length", "vehicle_age"]
        cat = ["region_code", "model"]
        X, T, y, t = train_test_split(
            df[num + cat],
            df[target],
            stratify=df[target],
            random_state=42,
            test_size=0.2,
        )
    prep = ColumnTransformer(
        [
            (
                "values",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                num,
            ),
            (
                "codes",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                cat,
            ),
        ]
    )
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    if approval:
        cv = list(
            StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
                X, y, df.loc[X.index, "customer_id"]
            )
        )
    metric = "roc_auc" if approval else "average_precision"
    folder = "results/approval/" if approval else "results/"
    rows = {}
    fitted = {}
    for name, (clf, key, values) in candidates().items():
        pipe = make_pipeline(prep, clf)
        search = GridSearchCV(
            pipe,
            {pipe.steps[-1][0] + "__" + key: values},
            scoring=metric,
            cv=cv,
        )
        search.fit(X, y)
        model = search.best_estimator_
        fitted[name] = model
        scores = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        a, b, c = m.precision_recall_curve(y, scores)
        cut = c[np.argmax((2 * a * b / (a + b + 1e-14))[:-1])]
        if approval:
            fpr, tpr, threshold = m.roc_curve(y, scores)
            cut = threshold[1 + np.argmax((tpr - fpr)[1:])]
        rows[name] = dict(
            CV=search.best_score_,
            SD=search.cv_results_["std_test_score"][search.best_index_],
            Train=(m.roc_auc_score if approval else m.average_precision_score)(
                y, model.predict_proba(X)[:, 1]
            ),
            cut=cut,
            param=str(search.best_params_),
        )
        print(name, rows[name], flush=True)
    best = max(rows, key=lambda k: rows[k]["CV"])
    for name, model in fitted.items():
        p = model.predict_proba(T)[:, 1]
        h = p >= rows[name]["cut"]
        f, r, _ = m.roc_curve(t, p)
        ix = np.linspace(0, len(f) - 1, min(len(f), 250), dtype=int)
        rows[name].update(
            AP=m.average_precision_score(t, p),
            Accuracy=m.accuracy_score(t, h),
            Precision=m.precision_score(t, h, zero_division=0),
            Recall=m.recall_score(t, h),
            F1=m.f1_score(t, h),
            AUC=m.roc_auc_score(t, p),
            Loss=m.log_loss(t, p),
            matrix=m.confusion_matrix(t, h).tolist(),
            roc=[f[ix].tolist(), r[ix].tolist()],
        )
    pd.DataFrame(rows).T.drop(columns=["roc", "matrix"]).to_csv(
        folder + "comparison.csv"
    )
    model = fitted[best]
    joblib.dump(
        model,
        "models/approval.joblib" if approval else "models/best_model.joblib",
        compress=3,
    )
    from src.analysis import summarize

    summary = summarize(df, target, X, T, t, model, rows[best]["cut"], num, cat)
    with open(folder + "dashboard.json", "w") as out:
        json.dump(
            dict(
                train_n=len(X),
                test_n=len(T),
                best=best,
                rows=rows,
                target=target,
                **summary
            ),
            out,
            allow_nan=False,
            default=float,
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        train()
