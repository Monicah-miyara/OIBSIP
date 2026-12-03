# ✉️ Spam Detection with Machine Learning (NLP)
**OIBSIP · Data Science Track · Task 4**

An NLP binary classifier that separates **spam** from legitimate (**ham**) messages.

## Tech stack
Python · pandas · scikit-learn (TF-IDF, Naive Bayes, Logistic Regression, SVM) · NLTK · WordCloud · Jupyter Notebook

## Dataset
The **SMS Spam Collection** (UCI Machine Learning Repository), the dataset recommended in the task card: 5,574 messages, 5,171 unique after removing exact duplicates (about 12.7% spam). Stored in `data/sms_spam.tsv`. The same techniques apply to e-mail, but scores on real e-mail would be lower.

## What the notebook does
1. Load data, check class distribution (spam vs ham counts and percentages), remove duplicates *before* splitting to avoid leakage.
2. **Preprocessing:** lower-case → numbers replaced by a `num` token → punctuation removal → stop-word removal (NLTK) → Porter stemming.
3. **TF-IDF** (unigrams + bigrams), with a markdown explanation of what TF-IDF measures. Fitted on the training set only.
4. Stratified 80/20 split; train **Multinomial Naive Bayes**, **Logistic Regression** and **Linear SVM**.
5. Evaluate: accuracy, precision, recall, F1, confusion matrices (spam = positive class).
6. Discussion of **why recall matters** (and why precision matters too).
7. Strongest spam/ham words, **word clouds** (bonus), and predictions on new messages.

## Results (test set, 1,035 messages)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Linear SVM | 0.984 | 0.945 | 0.924 | 0.934 |
| Multinomial Naive Bayes | 0.982 | 0.959 | 0.893 | 0.925 |
| Logistic Regression | 0.978 | 0.875 | 0.962 | 0.916 |

* **Best model: Linear SVM** (highest F1 on the spam class).
* Naive Bayes is the most cautious (best precision), Logistic Regression catches the most spam (best recall) but flags more real messages.
* Accuracy alone is misleading because only ~13% of messages are spam.

## Screenshots
| | |
|---|---|
| ![Class distribution](images/01_class_distribution.png) | ![Confusion matrices](images/03_confusion_matrices.png) |
| ![Top words](images/04_top_words.png) | ![Word clouds](images/05_wordclouds.png) |

## Folder structure
```
DataScience-Task4-EmailSpamDetection/
├── EmailSpamDetection.ipynb
├── README.md
├── requirements.txt
├── data/sms_spam.tsv
├── images/
└── outputs/model_results.csv
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook EmailSpamDetection.ipynb   # NLTK stop-words are downloaded automatically
```
