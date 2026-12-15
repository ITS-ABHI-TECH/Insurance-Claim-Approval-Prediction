import unittest
from app import app, data, model
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, average_precision_score


class Checks(unittest.TestCase):
    client = app.test_client()

    def test_score(self):
        r = self.client.post("/api/predict", json=data["sample"])
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["target"], data["target"])
        self.assertAlmostEqual(
            r.json["score"],
            model.predict_proba(
                pd.DataFrame([data["sample"]])[model.feature_names_in_]
            )[0, 1],
        )

    def test_invalid(self):
        for row in [
            {},
            [],
            dict(data["sample"], model="unknown"),
            dict(data["sample"], vehicle_age=-1),
            dict(data["sample"], vehicle_age=True),
            dict(data["sample"], extra=1),
        ]:
            self.assertEqual(
                self.client.post("/api/predict", json=row).status_code, 400
            )

    @unittest.skipUnless(
        __import__("pathlib").Path("data/raw/Insurance claims data.csv").exists()
        and data["target"] == "claim_status",
        "requires original CSV",
    )
    def test_source(self):
        df = pd.read_csv("data/raw/Insurance claims data.csv")
        self.assertEqual(
            (len(df), df.claim_status.sum()), (data["n"], data["positive"])
        )
        for k, (labels, rates, counts) in data["groups"].items():
            key = pd.qcut(df[k], 6, duplicates="drop") if k in data["cols"] else df[k]
            g = df.groupby(key, observed=True).claim_status
            self.assertEqual(counts, g.size().tolist())
            self.assertEqual(rates, (g.mean() * 100).round(3).tolist())
        _, test = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df.claim_status
        )
        scores = model.predict_proba(test[model.feature_names_in_])[:, 1]
        best = data["rows"][data["best"]]
        self.assertAlmostEqual(
            average_precision_score(test.claim_status, scores), best["AP"]
        )
        self.assertEqual(
            confusion_matrix(test.claim_status, scores >= best["cut"]).tolist(),
            best["matrix"],
        )


class ApprovalChecks(unittest.TestCase):
    def test_decisions(self):
        from app import decisions as d, approval_model

        client = app.test_client()
        row = d["sample"]
        result = client.post("/api/approval", json=row).json
        self.assertEqual(result["target"], "approval")
        self.assertAlmostEqual(
            result["score"],
            approval_model.predict_proba(
                pd.DataFrame([row])[approval_model.feature_names_in_]
            )[0, 1],
        )
        for bad in [
            {},
            dict(row, region="invalid"),
            dict(row, claim_amount=-3),
            dict(row, claim_amount="1000"),
            dict(row, gender="extra"),
        ]:
            self.assertEqual(client.post("/api/approval", json=bad).status_code, 400)
        for prefix in ["/", "/policy/"]:
            from app import pages

            for page in pages:
                self.assertEqual(client.get(prefix + page).status_code, 200)

    @unittest.skipUnless(
        __import__("pathlib").Path("data/raw/insurance_claims_dataset.csv").exists(),
        "requires supplementary data",
    )
    def test_group_holdout(self):
        from app import decisions as d, approval_model
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.metrics import roc_auc_score

        df = pd.read_csv("data/raw/insurance_claims_dataset.csv")
        df.columns = df.columns.str.lower()
        self.assertEqual(
            df.claim_status.value_counts().to_dict(),
            dict(Approved=32053, Rejected=5520, **{"Under Review": 12427}),
        )
        df = (
            df[df.claim_status != "Under Review"]
            .copy()
            .rename(columns={"age": "customer_age"})
        )
        df["approval"] = df.claim_status.eq("Approved")
        for k, (labels, rates, counts) in d["groups"].items():
            key = pd.qcut(df[k], 6, duplicates="drop") if k in d["cols"] else df[k]
            g = df.groupby(key, observed=True).approval
            self.assertEqual(g.size().tolist(), counts)
            self.assertEqual((100 * g.mean()).round(3).tolist(), rates)
        a, b = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
                df, groups=df.customer_id
            )
        )
        self.assertFalse(set(df.customer_id.iloc[a]) & set(df.customer_id.iloc[b]))
        test = df.iloc[b]
        scores = approval_model.predict_proba(test[approval_model.feature_names_in_])[
            :, 1
        ]
        best = d["rows"][d["best"]]
        self.assertAlmostEqual(roc_auc_score(test.approval, scores), best["AUC"])
        self.assertEqual(
            confusion_matrix(test.approval, scores >= best["cut"]).tolist(),
            best["matrix"],
        )
