# Dataset provenance and label audit

## Original upload

Sergey Litvinenko, [Insurance Claims Dataset](https://www.kaggle.com/datasets/litvinenko630/insurance-claims). The [publisher metadata](https://www.kaggle.com/api/v1/datasets/view/litvinenko630/insurance-claims) describes forecasting claims versus non-claims. The downloaded Insurance claims data.csv and the user's extracted CSV each have 11,787,503 bytes and the identical SHA-256 digest below.

99d5ae7398e6fb1983701977295e0417d8bcee9c60b17ad73b08841bef194d29

The card describes potential features that are absent from the file. It supplies no field-level approval coding. We interpret the minority flag as the claim occurrence indicator in this context and retain the literal flag name. No time horizon, unit of subscription length or final decision is inferred. The dataset has 58,592 policies and 41 columns.

## Supplementary decision study

Muhammad Umair, [Insurance Claims Dataset 2026 | FD & RA](https://www.kaggle.com/datasets/mmumairkhattak/insurance-claims-dataset-2026-fd-and-ra). The [publisher metadata](https://www.kaggle.com/api/v1/datasets/view/mmumairkhattak/insurance-claims-dataset-2026-fd-and-ra) identifies Claim_Status as the approval outcome. Extract insurance_claims_dataset.csv. SHA-256 follows.

93e84d2b8ea33d2e7098db2d09e464d0c05980ada36a6d8fdf043d6640d049d4

The card advertises 40 features. The actual CSV has 16 columns and the bundled dictionary uses generic descriptions. The publisher does not document sampling or insurer provenance. Treat the file as an educational dataset of uncertain origin, possibly simulated. Its explicit labels support an academic experiment only. No records were generated or joined. The archive's notebook was neither used nor executed.

All 50,000 rows have unique Claim_ID, with no missing values or exact duplicates. Approved maps to 1 and Rejected to 0. Under Review is excluded. Every Under Review record has Fraud_Flag Yes and every resolved record has No. Including this field would confuse workflow with decisions. Settlement_Amount is downstream and excluded. Treating pending cases as negatives would create spurious performance. Repeated Customer_ID values require grouped evaluation. Policy numbers can repeat and the file lacks dates, so customer grouping alone cannot guarantee future validity.

The two sources use different observation units and label definitions. No policy field was transferred onto a claim. No raw data is included in the distribution.
