# Data-Pioneers-Capstone-
Predictive maintenance ML project using the AI4I 2020 dataset to classify industrial equipment failure using Logistic Regression, Random Forest, and Gradient Boosting.
This notebook was developed as a Data Science Cohort 5 Capstone Project by Group 8 — Data Pioneers. It builds a binary classification pipeline to predict machine failure from sensor and operational data.
The workflow covers end-to-end data science: data cleaning and quality correction, exploratory data analysis identifying torque and tool wear as the strongest failure predictors, feature engineering of three composite variables, handling of severe class imbalance (3.4% failure rate) using SMOTE, and training and evaluation of three classifiers. Key findings include a critical tool wear threshold at 190 minutes where failure rate jumps from 2.6% to 9.6%, and Type L machines carrying the highest failure risk. The best overall model achieved an F1 score of 0.80 through threshold tuning at 0.7825, with Random Forest selected as the preferred model balancing recall and precision for a real-world maintenance context.
Dataset: AI4I 2020 Predictive Maintenance Dataset (10,000 rows)
Libraries: pandas, numpy, scikit-learn, imbalanced-learn, matplotlib, seaborn
Group: Data Pioneers — Cohort 5, Group 8
