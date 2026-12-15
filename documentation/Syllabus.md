# INT234 | Session 2026–27

Mapping follows both pages of the supplied LPU outline. P denotes a numbered practical.

| Unit and labs | Scope | File and dashboard | Learning outcome |
|---|---|---|---|
| I, P1–2 | Core. Types, missingness, duplicate audit, standardization, encoding and supervised learning | src/train.py and src/analysis.py · Exploration | Distinguish fields from labels and fit transformations within folds. |
| II, P3 | Partial. Logistic regression and Pearson correlation | src/train.py and src/analysis.py · Exploration, Models | Interpret log odds and weak linear relationships. OLS, linear and polynomial prediction, MAE, MSE, RMSE and R² address different targets. |
| III, P4–5 | Core. Lazy KNN, probabilistic NB, tree rules, calibrated linear SVM and classification metrics | src/train.py · Models | Explain ranking versus fixed-cutoff errors and read a confusion matrix. |
| IV, P6–7 | Out of scope. K-means, hierarchical linkage and association rules | No implementation · Methodology explains the supervised objective | Clusters describe similarity. They cannot recover decision labels. No transaction baskets are available. |
| V, P8–9 | P9 implemented. Feedforward MLP with early stopping. P8 PCA omitted | src/train.py · Models | Explain nonlinear hidden units. Four interpretable source fields provide little motivation for component compression. |
| VI, P10 | Core. Bagging, Random Forest, histogram boosting and train–validation gaps | src/train.py · Models | Compare variance reduction with sequential error correction and recognize weak fit. |
| Supplement | Calibration, error rates by age, permutation importance and one-input comparisons | src/analysis.py and app.py · Models, Factors, Prediction | Distinguish sensitivity from causal explanation and detect uneven errors. |

No unsupervised experiment is presented as completed. The supplied data supports the classification practicals only as a policy flag benchmark.

## Decision study extension

The same Unit I–III, V and VI scripts and pages run independently on the decision-labelled file. Unit I adds exclusion of unresolved cases and customer grouping. Unit III uses approval as positive and ROC AUC for ranking. Unit VI demonstrates strong overfitting, with forest training AUC 0.8808 versus test AUC 0.4925. The learning objective is to separate a functioning classifier from evidence of predictive utility. See Sources.md.
