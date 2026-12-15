# Insurance-Claim-Approval-Prediction

[Open the live Policy Atlas dashboard](https://its-abhi-tech.github.io/Insurance-Claim-Approval-Prediction/) · INT234 Project 28

## Project brief

Build a classification model to predict whether an insurance claim is likely to be approved using customer demographics, policy information, claim characteristics, property/vehicle details, and previous claims. Compare models and analyze important risk factors.

## Implementation

[Report](documentation/INT234_Report.pdf) · [Slides](documentation/INT234_Presentation.pptx) · [Model results](results/approval/comparison.csv) · [Syllabus](documentation/Syllabus.md)

Can an insurer predict approval at claim submission? The supplied policy file lacks documented approval decisions. The app retains the uploaded policy benchmark and trains a separate approval classifier on explicit supplementary decisions. No rows are joined. See [Source audit](documentation/Sources.md).

### Earlier dashboard screenshots

The live demo uses the redesigned interface.

![Portfolio](documentation/ApprovalOverview.png)
![Scoring](documentation/ApprovalPrediction.png)

## Run the supplied ZIP in VS Code

Clone the repository or extract the entire folder. Open it in VS Code and select Python 3.12. In a Windows PowerShell terminal run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

On macOS or Linux run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Visit http://127.0.0.1:5050 and choose Prediction → Use sample → Predict. Stop with Ctrl+C. After installation all charts and scoring run offline. On Windows substitute .\.venv\Scripts\python.exe for python below. Load only trusted Joblib files.

## Reproduce training

The dataset is private to your workflow. For approval training extract insurance_claims_dataset.csv from the supplementary Kaggle archive linked in Sources.md into data/raw/. For the policy experiment extract Insurance claims data.csv from your original archive into data/raw/. This repository includes both fitted models. Only load trusted Joblib files. Run these commands from the project root.

```bash
python -m src.train
python -m src.train --approval
python -m unittest discover -s tests
```

Training replaces the current model and dashboard results. Back up both before switching tasks. Restart Flask after training. Eight scikit-learn pipelines use stratified folds and F1 cutoffs. Random Forest won with CV AP 0.1055, test AP 0.1015, AUC 0.6546 and F1 0.1748. See results/comparison.csv and documentation/INT234_Report.pdf for limitations. 58,592 policies, 3,748 positive flags. Units and prediction horizon are unspecified.

## Insurance-Claim-Approval-Prediction

The default dashboard uses the supplementary decision study. Select Original policy data to explore your upload. The corresponding models are models/approval.joblib and models/best_model.joblib. Both training commands are optional when using the included models. The --approval option reads only the second CSV, and saves independent outputs under results/approval/. The source audit documents the exact versions. No Kaggle account or CSV is needed to run the extracted ZIP.

Approval training excludes 12,427 unresolved cases, holds out customers and ranks classifiers by grouped CV ROC AUC. Random Forest achieved CV 0.5088 and test 0.4925, near chance. The interactive class uses a training-only Youden threshold. Use this demonstration only for education. The form score is not a validated personal probability. In the approval view positive means approved. Use POST /api/approval with the sample object from results/approval/dashboard.json. The original policy benchmark uses POST /api/predict.

## Code and outputs

- src/train.py loads data, selects features, fits and evaluates eight classifiers, chooses cutoffs and saves a pipeline.
- src/analysis.py generates profiles, IQR counts, correlations, grouped rates, permutation effects, calibration and age audit with Pandas, NumPy, Matplotlib and Seaborn.
- app.py serves Flask, packaged Plotly and POST /api/predict. Send the JSON object stored in results/dashboard.json under sample. The response supplies target, score, cut, flag and differences. Invalid input returns HTTP 400.
- templates/main.html and static/ contain the six views, responsive CSS and JavaScript.
- models/ stores the fitted pipeline. results/ contains derived data. documentation/ includes the academic submission and screenshots.
- tests/test_system.py checks input validation and scoring. tests/browser.py exercises pages against a running app. For optional browser tests install playwright==1.62.0 and run python -m playwright install chromium then python tests/browser.py. CHROME can point to an installed Chromium executable.

## GitHub and hosting

Initialize Git with git init, review git status and git diff --cached after staging, then commit and push to your own repository. The ignore file excludes raw data, additional model binaries, environments and credentials. Inspect aggregates, samples and screenshots for privacy and permissions before publication. Never push a private decision extract.

Use a Python 3.12 web service. Install requirements with pip install -r requirements.txt. Privately mount both matching trusted models at models/best_model.joblib and models/approval.joblib before startup. Keep each dashboard.json paired with it. Use the Procfile start command with the host's PORT variable. Test / and a sample request at the assigned HTTPS address. For a purchased domain add a subdomain such as lab in the host's custom domain panel. At the registrar add the exact verification TXT if requested and point the lab CNAME at the assigned host name. For an apex domain follow the host's specified A or ALIAS records. Preserve unrelated mail records. Verify DNS, enable managed TLS, redirect HTTP to HTTPS and retest the form. Restrict access before any private use. The hosted demo uses a separate static build.

## Presentation build

GitHub Pages publishes the static dashboard from the root of the `gh-pages` branch. The Python source remains on `main`.

The local Flask app uses the Python endpoints. The hosted version runs equivalent exported tree traversal in browser JavaScript. With both original CSVs present, python export_site.py generates ../atlas/dist. Hosted scores matched Python for 200 rows per study. The academic report and slides retain screenshots of the earlier UI.
