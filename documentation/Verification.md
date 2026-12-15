# Final verification | Two studies

Five tests passed with both source files available. Both saved pipelines loaded. The original policy tests are detailed below. The additional approval tests check valid and invalid API requests, every page route, source counts, all grouped rates, disjoint customer sets, held-out ROC AUC and confusion cells. Chromium exercised 24 page and width combinations across the two studies with no failed requests or script errors. The approval fit used the clean environment. External deployment and actual insurer use remain untested.

# Verification record

- Clean Python 3.12 virtual environment installed requirements. Flask started with the shipped pipeline. Training ran separately with the pinned ML packages.
- Eight models completed two-setting, three-fold searches plus out-of-fold scoring. The saved forest reloaded. Independent recalculation reproduced test AP and confusion counts.
- Three unittest checks passed with the source CSV present. Source checks cover counts and all plotted group rates. Valid JSON matched direct model inference. Empty, array, extra field, unknown category, Boolean and negative age requests returned 400.
- Chromium ran the six navigation links at 1360 × 900 and 390 × 900. No page-level horizontal overflow, page errors or failed asset requests. Plot containers initialized. Sample prediction and reset passed at both widths. Full desktop captures accompany this report.
- Source-dependent checks skip if the private CSV is absent. No external host, DNS or Windows machine was tested.
