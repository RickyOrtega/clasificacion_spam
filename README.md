# 📧 Spam Classifier in Python  

This project implements **pattern recognition in text** to classify messages as **SPAM** or **HAM** using **Machine Learning**.  

This project is based on [AbubakerElsiddig's code](https://github.com/be4ko) from Kaggle and [Ashfak Yeafi's dataset](https://www.kaggle.com/datasets/ashfakyeafi/spam-email-classification/data) from Kaggle too

It includes:  
- `model.py` → Trains a model with `email.csv` (SMS/email dataset).  
- `ui.py` → Console interface to test the model with your own messages.  

---

## 🚀 Requirements  

- Python 3.9+  
- Packages:  
  ```bash
  pip install scikit-learn pandas matplotlib joblib
  ```

---

## 📂 Files  

- **email.csv** → dataset with two columns:  
  - `Category` → label (`ham` or `spam`).  
  - `Message` → the text of the message.  

  Example:
  ```csv
  Category,Message
  ham,"Ok lar... Joking wif u oni..."
  spam,"Free entry in 2 a wkly comp to win FA Cup final tkts!"
  ```

- **model.py** → trains the classifier and saves the model as `spam_model.joblib`.  
- **ui.py** → loads the model and allows you to type messages to classify them.  

---

## 🧠 Training the model  

Run:  
```bash
python model.py --csv email.csv --model nb --save spam_model.joblib
```

Parameters:  
- `--csv` → input dataset (default `email.csv`).  
- `--model` → algorithm to use:  
  - `nb` → Naive Bayes  
  - `svm` → Support Vector Machine (linear)  
  - `logreg` → Logistic Regression  
- `--save` → path where the model will be stored (`spam_model.joblib` by default).  

The script outputs:  
- **Class distribution** (ham/spam).  
- **Accuracy and classification report**.  
- **Confusion matrix** (displayed as a plot).  

---

## 💬 Testing the classifier  

After training and saving the model, run:  
```bash
python ui.py --model spam_model.joblib
```

This will launch a console interface:  

```
==============================================
   SPAM vs HAM Classifier  (Ctrl+C to exit)
==============================================

Enter a message: Congratulations! You won a free prize!
=> Prediction: SPAM (confidence approx: 98.3%)

Enter a message: Hey Ricky, see you tomorrow in class
=> Prediction: HAM (confidence approx: 95.7%)
```

---

## 📊 Example output (Naive Bayes with SMS Spam Collection dataset)

```
Accuracy: 0.974
=== Classification Report ===
              precision    recall  f1-score   support

         ham       0.98      0.99      0.99       966
        spam       0.96      0.90      0.93       149

    accuracy                           0.97      1115
   macro avg       0.97      0.95      0.96      1115
weighted avg       0.97      0.97      0.97      1115
```

---

## 🔮 Possible extensions  

- Create a **GUI with Tkinter** (popup window for input).  
- Experiment with other ML or deep learning algorithms.  
- Use modern embeddings (BERT, transformers).  
- Export as a REST service with **FastAPI** or **Flask**.  
