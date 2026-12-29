# Spam Message Detector

A Streamlit app that classifies a message as spam or ham (legitimate) and displays the model's estimated spam probability. I built it to explore how word choice affects classification and why a model with high accuracy can still miss suspicious messages.

## What I found

**Multinomial Naive Bayes with Bag of Words** achieved the highest spam F1 on my development split, at **91.87%**. Switching that classifier to TF-IDF raised precision to 100% but lowered recall to 64.06%. Every message it flagged was spam in this sample, yet it missed more than a third of the spam.

| Classifier | Text features | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | Bag of Words | **98.06%** | 95.76% | **88.28%** | **91.87%** |
| Multinomial Naive Bayes | TF-IDF | 95.54% | **100.00%** | 64.06% | 78.10% |
| Logistic regression | Bag of Words | 97.09% | 96.23% | 79.69% | 87.18% |
| Logistic regression | TF-IDF | 96.51% | 96.94% | 74.22% | 84.07% |
| Logistic regression | Grid search selection | 97.19% | 90.24% | 86.72% | 88.45% |
| Multinomial Naive Bayes | Grid search selection | 97.97% | 95.73% | 87.50% | 91.43% |

I reviewed the same 20% split throughout development. These scores describe that split. A fresh evaluation set would help establish how well the model generalizes.

## Run locally

From the project directory, create a virtual environment and install the dependencies. These commands use Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The app expects a fitted pipeline in `spam_detector.pkl`. If you already trained it locally, skip to the launch command. Otherwise, place a labeled `spam.csv` in the project directory and run the training script first.

```powershell
python train.py
python -m streamlit run app.py
```

Open the local address shown in the terminal. Try “Are you free for lunch tomorrow?” and “Claim your free prize today!” to see how the model scores two different uses of *free*.

### Training data

The CSV needs two columns, `Category` and `Message`. Categories are lowercase `ham` or `spam`. The rows below illustrate the format.

```csv
Category,Message
ham,Are you free for lunch tomorrow?
spam,Claim your free prize today!
```

The training data and generated model are excluded from version control. Reproducing the reported scores requires the original dataset and training configuration.

## How it works

1. **Clean the data.** Remove incomplete rows, exclude identical messages with conflicting labels, and deduplicate the remaining messages.
2. **Split the data.** Reserve 20% for evaluation using a stratified split with random seed 42.
3. **Compare classifiers.** Train Multinomial Naive Bayes and logistic regression with word counts and TF-IDF features.
4. **Tune the models.** Use five-fold stratified cross-validation and GridSearchCV to compare configurations by spam F1. The pipeline fits the vectorizer inside each training fold.
5. **Make predictions.** Joblib saves the fitted vectorizer and classifier together. The Streamlit app can classify new messages without rerunning training.

## Project files

| File | Purpose |
|---|---|
| `train.py` | Clean the data, compare models, and save the fitted pipeline |
| `predict.py` | Load the pipeline and return a label and spam probability |
| `app.py` | Collect a message and display the prediction |
| `requirements.txt` | List the Python dependencies |

## Limitations and next experiment

In manual testing, the classifier recognized promotional messages more reliably than some account-related phishing examples. A unigram model loses word order, and unfamiliar terms contribute no evidence. The app also lacks sender and link context. A ham prediction cannot establish that a message is safe.

My next experiment is to evaluate a separate set of labeled phishing messages and legitimate account notifications. Comparing recall on those examples would help show whether more representative training data improves detection without flagging too many legitimate alerts.
