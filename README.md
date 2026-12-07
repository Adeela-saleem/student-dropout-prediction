# Student Dropout Prediction

A Logistic Regression model that estimates whether a student is at risk of dropping out.

**Live app:** _add your Streamlit link here_

## Dataset
[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697), UCI Machine Learning Repository (Realinho et al., 2021), CC BY 4.0. 4,424 records, 36 features.

Target: Dropout = 1, Enrolled/Graduate = 0.

## Workflow
1. Problem understanding
2. Data exploration
3. Cleaning and preprocessing (one-hot encoding, scaling)
4. Exploratory data analysis
5. Logistic Regression training (80/20 stratified split)
6. Evaluation
7. Risk prediction app

## Results
| Metric | Score |
|---|---|
| Accuracy | _add_ |
| Precision | _add_ |
| Recall | _add_ |
| F1-score | _add_ |
| ROC-AUC | _add_ |

## Risk levels
Below 30%: Low. 30% to under 60%: Medium. 60% and above: High.

## Use as an early-warning system
Advisors can use the risk level to decide whom to check on first and offer academic or financial support.

## Limitations
- Data comes from one institution in Portugal, so it may not apply elsewhere without retraining.
- The form asks for only some features; the rest use typical values.
- The model uses semester results, so it cannot give this estimate at the time of admission.
- Predictions support human judgement and should not be used to penalise students.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
