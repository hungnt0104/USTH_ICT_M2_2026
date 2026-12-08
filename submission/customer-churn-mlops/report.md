# Customer churn baseline

Of the 2,000 customers in the simulated dataset, 375 (18.75%) left the service. The three numeric features are `age`, `tenure_months` and `monthly_charges`. The four categorical features are `contract`, `internet_service`, `payment_method` and `paperless_billing`.

We used a stratified split with seed 42 to assign 1,600 customers to training and 400 to testing. Splitting first keeps information from the test set out of training. For example, the median used to fill a missing monthly charge comes only from training customers.

The pipeline fills missing numeric values with the median and scales each numeric feature. It fills missing categories with the most frequent value and applies one-hot encoding. With `handle_unknown="ignore"`, a new category gives zeros in the encoded columns for that feature, so the model can still make a prediction.

| Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---:|---:|---:|---:|---:|
| 80.25% | 30.00% | 4.00% | 7.06% | 0.767 |

Logistic regression classified 321 of 400 test customers correctly. Predicting that everyone would stay would score 81.25% accuracy because most customers stayed. Accuracy alone therefore gives a poor picture of how well the model finds customers who leave.

The model flagged 10 customers. Only 3 of them left, so a campaign based on these alerts would spend time or discounts on 7 customers who stayed. This is the cost of low precision. Of the 75 customers who left, the model missed 72. This is the cost of low recall: most customers who needed a retention offer would never receive one.

