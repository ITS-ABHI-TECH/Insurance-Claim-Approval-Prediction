# Insurance Claim Approval Prediction

## One-minute introduction

My project tests whether the information available when a claim arrives can predict its approval. I checked the uploaded file against Kaggle and found an exact match. The publisher describes the likelihood of a claim, which is different from its approval. I kept that analysis separate and found a second dataset with explicit decisions. I excluded cases still under review and tested eight classifiers on customers who never appeared in training. Random Forest led validation, but its test ROC AUC was only 0.4925. That is close to guessing. The dashboard lets us inspect the errors and try live predictions. My conclusion is that the pipeline works, but these inputs do not reliably distinguish an approval from a rejection. The next step is to collect better evidence available at filing.

## Five-minute faculty demonstration

### 0–1 minute | Open Overview

Show the assigned title. Click Original policy data and point to 58,592 policies. I verified the file by matching its SHA-256 digest against the Kaggle download. The publisher discusses claim likelihood. If I called every zero a rejection, I would incorrectly include policies that might never have submitted a claim. Return to Claim approval. This second dataset has 50,000 submissions. The 12,427 under review have no final outcome, so the correct denominator is 37,573. Of those, 32,053 were approved. That gives a base rate of 85.31%. No records were invented or merged.

### 1–2 minutes | Open Exploration

Hover over policy types. Auto has about 85.47% approval and Home about 85.20%. The bars look almost equal because they are. The difference is only about a quarter of a percentage point. I used claim amount, coverage and premium as numeric inputs, plus region, claim type and policy type as categories. I excluded settlement amount because it comes later. Every pending case has a fraud flag, so using that flag to describe approval could accidentally teach the model about the review process. Age and gender remain available for auditing. I standardized numeric values within each fold.

### 2–3 minutes | Open Models

The same customer can submit more than one claim. If their claims appeared on both sides of the split, the test could overstate performance on new customers. I used separate customers, giving 30,016 training records and 7,557 test records. The training stage compares two configurations for each of eight algorithms. I chose ROC AUC because simply predicting approval would achieve high accuracy while missing every rejection. Random Forest had the highest average validation AUC, around 0.509. Compare that with its training AUC of 0.881. The large drop warns that it learned sample-specific patterns.

### 3–4 minutes | Select Forest in the confusion matrix, then open Factors

The final test AUC was 0.4925. This is close to a random ranking. At my demonstration threshold, 524 rejected claims were predicted approved, while 3,583 approved claims were predicted rejected. Those errors could cost money or delay legitimate compensation. The high precision largely reflects how common approvals are. On Factors, shuffling the claim amount barely changed performance. Shuffling some other fields even improved it. I cannot claim any of these variables causes approval. The false approval rates also vary by age group. Removing age alone does not guarantee fairness.

### 4–5 minutes | Open Prediction, then Methodology

Choose Use sample and Predict. The server checks six values, loads the stored transformations and computes a model score. The class comes from comparing the score with the cutoff. The score is not reliable enough to describe an individual’s chance of approval. Change one category, submit again and inspect the difference. Reset the form. End on Methodology and explain the limitation. The publisher does not establish that these are real insurer records. For a stronger follow-up, I would obtain dated claims with policy exclusions, evidence completeness and previous claims, then test on a later period. Until that validation, this is an educational demonstration.

## Approval-specific questions

1. **What is positive?** An explicit Approved status. Rejected maps to zero. Pending cases are excluded.
2. **Why is 84.41% precision unimpressive?** The test set already contains 84.97% approvals.
3. **How did you choose the cutoff?** Maximize Youden J = sensitivity + specificity − 1 on out-of-fold training scores. The result was 0.86068.
4. **What is specificity?** Correct rejections divided by actual rejections, or 612/1136.
5. **Why is accuracy only 45.65%?** A near-random ranking and a cutoff that targets both classes produce many missed approvals.
6. **Why did the forest win?** Its mean validation AUC was numerically highest. The margin is small and provides no evidence of dependable superiority.
7. **Why not flip the output?** Reversing scores after viewing the test set adapts to the test. Even the reversed AUC would be near chance.
8. **Which fields are missing?** Filing dates, contract exclusions and prior claim counts. We cannot import them from unrelated policies.
9. **What is the next step?** Obtain verified pre-decision evidence, specify error costs and evaluate future cases.
10. **Which files should I show?** src/train.py handles grouped splits and model selection. src/analysis.py computes subgroup and permutation results. app.py loads and serves both models. tests/test_system.py independently checks scoring and metrics. tests/browser.py verifies navigation and sample submission.

# Oral defense | Project 28

## Alternative introduction for the original policy study

My project began with a question about insurance approval. Before choosing an algorithm I checked what one row represents. Every row describes a policy. The file has a binary flag, but nothing verifies that zero means a rejected claim. I therefore built a separate policy flag benchmark. I compared eight classifiers, kept the test data separate and selected Random Forest using average precision. The forest caught 351 of 750 positive cases, but it also raised 2,914 false alarms. My dashboard shows those mistakes alongside the score and explains how the score changes when one input changes. The main lesson is that a working prediction system can still answer the wrong question if we fail to verify the label. To study approval I need submitted claims with documented final outcomes.

## Optional five-minute policy walkthrough | Select Original policy data first

### Minute 1 • Open Overview and hover over the first subscription bar

Start with the unit of observation. A driver can own a policy without ever submitting a claim. If I put that driver in the rejected group, I am inventing a decision. The file contains 58,592 unique policies, with 3,748 positive flags. The first interval shows about 3.39% positive, compared with 6.40% overall. The rate increases across most intervals, though the final bin dips slightly. That pattern could reflect more time exposed to risk. I cannot claim that extending a subscription causes an event. The file supplies no dated sequence to test this.

### Minute 2 • Open Exploration and inspect the heatmap

The file has 41 fields with no empty cells or duplicate rows. I selected two numeric fields and two category codes. I retained unusual vehicle ages because an unusual value is not automatically a mistake. A model code is a name, so assigning it a numerical order would imply a relationship we do not know. I used separate indicator columns. The numeric features use training means and standard deviations. The heatmap describes linear relationships in the full sample. The predictive pipeline learns its transformations only inside training folds. This keeps the test distribution out of the fitted preprocessing.

### Minute 3 • Open Models and switch the matrix from Forest to MLP

Suppose I predict zero for every row. I get nearly 94% accuracy while missing every positive. That is why I use average precision to select a ranking. I tried two settings for each model with three validation folds. Forest scored 0.1055, slightly ahead of boosting at 0.1041. I would describe them as close. I chose a cutoff using training predictions from folds in which each scored row was held out. The resulting cutoff is roughly 7.91%. It is low because positive flags are uncommon and my rule rewards recovering positives. It is not a business standard.

### Minute 4 • Return to Forest, then open Factors

Read the matrix by row. Of the 750 true positives in the sense of recorded positive cases, the model detects 351 and misses 399. Of the zeros, it incorrectly flags 2,914. Only about one in nine alerts is correct. If this were a review queue it would create a large workload. Shuffling vehicle age damages average precision most, with subscription length close behind. A permutation test tells us how much the model relies on a field. It cannot tell us what would happen in the real world if we changed that field. Notice the higher false alarm rate in the oldest age band.

### Minute 5 • Open Prediction, click Use sample, then Predict and Reset

The sample is a training profile without the policy identifier. Flask checks all four values before calling the stored preprocessing and forest pipeline. The green meter displays the positive score. A score above the cutoff means the profile is flagged, even if that score is far below 50%. The comparison below replaces one field at a time with its training reference. Change subscription length to zero, submit again and compare the result. Reset clears the form. Finish on Methodology. For the original question I need claim submissions and final outcomes, information available at filing, and a later group of claims for validation.

## Viva questions and mathematics | Numerical examples below refer to the original policy study

1. **What is the target?** The supplied claim_status flag, coded zero or one. Its decision meaning is unverified.
2. **Why supervised learning?** Training pairs each profile with an observed label.
3. **Why not ordinary least squares?** A linear estimate can leave the zero-to-one interval and assumes a continuous response.
4. **What does logistic regression compute?** With weighted sum z, p = 1/(1+exp(−z)). Increasing z increases the score.
5. **What is a standardized value?** (x − training mean) / training standard deviation. It puts age and duration on comparable scales.
6. **How does min-max normalization differ?** It subtracts the minimum and divides by the range. New data can fall outside the training range.
7. **What is leakage?** Learning from future information or test rows. A settlement amount known only after approval would leak the answer.
8. **What is stratification?** Keeping the positive proportion similar in training and test sets.
9. **Why use a pipeline?** Every validation fold fits its own transformations, and the saved model repeats them at prediction time.
10. **How does KNN work?** Find the k closest encoded profiles and average their binary labels. Euclidean distance is the square root of summed squared differences.
11. **What makes Naive Bayes naive?** It multiplies feature likelihoods given a class as if features were conditionally independent, then weights by the class prior.
12. **Why Gaussian NB?** It provides a simple density baseline. Gaussian assumptions fit binary indicator columns poorly.
13. **How does a tree split?** It searches for a reduction in weighted impurity. Binary Gini impurity is 2p(1−p).
14. **How does SVM work?** It seeks a large margin between classes while penalizing mistakes. Calibration maps its decision score to a probability estimate.
15. **What is bagging?** Fit multiple learners on bootstrap samples and combine them to reduce variability.
16. **What makes a forest different?** Random feature subsets make the trees less alike. The classifier averages tree probabilities.
17. **What is boosting?** Each new tree corrects remaining loss gradients from the preceding ensemble.
18. **What does an MLP learn?** A hidden layer transforms weighted sums through a nonlinear function such as max(0,z). Backpropagation adjusts weights to reduce loss.
19. **Why early stopping?** Stop when validation performance no longer improves, reducing unnecessary fitting.
20. **What is overfitting?** Training performance exceeds generalization. The single tree loses about 0.0265 AP from training to CV.
21. **What is underfitting?** Poor fit on training and validation. The MLP may have learned little useful structure.
22. **How is precision computed?** TP/(TP+FP) = 351/3265 = 10.75%.
23. **How is recall computed?** TP/(TP+FN) = 351/750 = 46.8%.
24. **What is F1?** 2PR/(P+R), the harmonic mean of precision and recall. The forest scores 0.1748.
25. **What is accuracy?** (TP+TN)/N = 8406/11719, about 71.73%.
26. **What is ROC AUC?** The probability a random positive outranks a random negative, counting ties as half. The forest scores 0.6546.
27. **What is AP?** Sum each gain in recall multiplied by the corresponding precision. Random ranking is near the base rate.
28. **What is log loss?** Average negative log probability assigned to the true label. Confident errors are heavily penalized.
29. **Why this forest?** Its 70 trees with a minimum leaf size of 120 gave the highest mean validation AP. Boosting was close.
30. **Why not select by test AUC?** Repeatedly picking winners on the test set makes it part of model selection.
31. **What does raising the threshold do?** It cannot increase the number flagged. Recall cannot increase and precision may improve.
32. **What is calibration?** Among profiles scoring near 10%, we would like about 10% observed positives.
33. **How do you detect outliers?** Flag values outside Q1 − 1.5 IQR and Q3 + 1.5 IQR. Investigate before removing them.
34. **What is PCA?** Orthogonal directions of maximum variance. It can compress features but does not guarantee better class separation.
35. **Could K-means supply approval labels?** No. It minimizes squared distances to cluster centers without observing decisions. Different initial centers can give different partitions.
36. **What is hierarchical linkage?** Single uses the nearest pair, complete the farthest, average the mean distance and centroid the center distance.
37. **Why omit association rules?** These rows do not describe item baskets. Confidence P(B given A) does not establish a claim decision.
38. **How do you assess fairness?** Compare false positive rates and recall across groups, examine sample sizes and investigate proxy features.
39. **Is the meter an approval probability?** No. It estimates the supplied flag. Calibration and timing limit its interpretation.
40. **What would complete Project 28?** Independently documented adjudicated claims, predictors frozen at submission and validation on later cases.
