# Consumer Financial Complaint Product Classification Using NLP and Machine Learning

An NLP multiclass text classification project that predicts the financial **product** a consumer complaint is about, using the text of the complaint **issue**. Includes a Jupyter Notebook, trained model, and a Streamlit web application.

**Live app:** _not deployed yet. Add your Streamlit link here after deployment._

## Objective and problem statement
Sorting consumer complaints to the correct financial product by hand is slow. This project builds a model that automatically predicts the product category from the complaint issue text.

## Dataset
- Source: Consumer Financial Protection Bureau (CFPB) Consumer Complaints, <https://www.consumerfinance.gov/data-research/consumer-complaints/>
- File: `dataset/CFPB_Complaints.xlsx` (instructor-approved), 1,499 records, 18 columns
- **Input (X):** `issue`, **Target (y):** `product`
- `consumer_complaint_narrative` is completely empty in this file, so it is not used.

| Product (class) | Samples |
|---|---:|
| Mortgage | 531 |
| Debt collection | 305 |
| Credit reporting | 220 |
| Credit card | 165 |
| Bank account or service | 159 |
| Student loan | 60 |
| Consumer Loan | 45 |
| Money transfers | 14 |

Data quality: no missing values in `issue` or `product`, no duplicate rows, no empty texts. The `issue` column has only 59 distinct texts, and only 2 of them map to more than one product (see Limitations).

## Technologies
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib, Streamlit.

## Text preprocessing
Lowercasing, replacing punctuation with spaces, removing extra whitespace, and handling missing text (`preprocessing.py`). Stopword removal and stemming were deliberately not used because the texts are only 1-7 words long and every word can carry meaning. The same `clean_text` function is used in the notebook and in the app.

## Method
- Stratified 80/20 train-test split, `random_state=42` (1,199 train / 300 test)
- TF-IDF (word unigrams and bigrams), fitted on training data only to avoid data leakage
- Models: Multinomial Naive Bayes and Logistic Regression (`class_weight="balanced"`, `max_iter=1000`)
- Metrics: accuracy, weighted and macro precision/recall/F1, classification report, confusion matrices, plus 5-fold stratified cross-validation as a supporting check

## Results (test set, 300 samples)
| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.9767 | 0.9692 | 0.9767 | 0.9720 | 0.8381 | 0.8423 | 0.8370 |
| Logistic Regression | 0.9900 | 0.9911 | 0.9900 | 0.9899 | 0.9785 | 0.9710 | 0.9723 |

5-fold cross-validated macro F1: Naive Bayes 0.8422, Logistic Regression 0.9524.

Confusion matrices: `results/confusion_matrix_nb.png`, `results/confusion_matrix_lr.png`.

## Model selection
**Logistic Regression** was selected because it has the highest macro F1 (which treats all 8 classes equally and is the key metric for imbalanced data), and the cross-validation result agrees. Naive Bayes scored lower mainly because it misclassified all 3 Money transfers test samples. Logistic Regression supports `predict_proba()`, so the app shows genuine probability estimates.

## Streamlit application
`app.py` loads `best_model.pkl` and `tfidf_vectorizer.pkl` (never retrains), cleans the input, predicts the product, and shows the confidence plus a probability chart for all 8 classes. It handles empty input, warns when the text contains no words seen in training, and flags low-confidence predictions.

## Repository structure
```
CFPB-Multiclass-Text-Classification/
├── CFPB_Multiclass_Text_Classification.ipynb
├── app.py
├── preprocessing.py
├── best_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── README.md
├── dataset/
│   ├── CFPB_Complaints.xlsx
│   └── dataset_access_information.txt
└── results/   (charts and CSV tables)
```

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
To re-train, open the notebook in Jupyter or Google Colab and run all cells (it regenerates the `.pkl` files and results). The `.pkl` files must be created with the same scikit-learn version listed in `requirements.txt`.

## Deployment (Streamlit Community Cloud)
1. Push this folder to a GitHub repository.
2. Sign in at <https://share.streamlit.io> with GitHub.
3. Click **Create app**, choose the repository and branch, set the main file to `app.py`.
4. In advanced settings choose a Python version supported by the pinned scikit-learn, then **Deploy**.

## Limitations
- The `issue` text is very short and standardized (59 distinct phrases), so the task is close to matching a phrase to a product. Any model that only sees the exact issue text is capped at about 99.27% accuracy, and high scores mostly reflect this structure rather than deep language understanding.
- Money transfers has only 14 samples (3 in the test set), so its metrics are unstable.
- TF-IDF ignores words not seen in training, so unfamiliar wording gives unreliable predictions.
- One dataset and one train-test split (supported by cross-validation).

## Conclusion
TF-IDF with Logistic Regression classifies CFPB complaint issues into 8 product categories with 99.0% test accuracy and 0.9723 macro F1. Using the free-text complaint narrative (empty in this file) and more data for small classes would make the task more realistic.
