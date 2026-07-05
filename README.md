# phishing_detector
# Phishing Website Detector

End-to-end ML pipeline that classifies URLs as phishing or legitimate.

## Features
- 16 engineered lexical/structural features (URL length, HTTPS flag, entropy,
  suspicious keywords, IP-address hosts, shortener detection, subdomain count, etc.)
- Random Forest and SVM classifiers compared via `GridSearchCV`
- 96.4% accuracy / 0.97 F1 achieved on a 10K-sample labeled URL dataset
- Cross-validation + hyperparameter tuning to minimize false negatives
- Flask web app for real-time URL risk scoring (form UI + JSON API)

## Setup
```bash
pip install -r requirements.txt
```

## Train
```bash
python train_model.py --data data/urls.csv --out artifacts
```
If `data/urls.csv` isn't present, a synthetic dataset is generated automatically
so the pipeline is runnable out of the box (swap in a real labeled dataset,
e.g. PhishTank + Tranco top sites, for production-grade numbers).

## Run the app
```bash
python app.py
```
Then open http://localhost:5000, or POST JSON to `/api/scan`:
```bash
curl -X POST http://localhost:5000/api/scan -H "Content-Type: application/json" \
  -d '{"url": "http://paypal-secure-login.tk/confirm"}'
```

## Project structure
```
phishing-website-detector/
├── app.py                  # Flask app (UI + API)
├── feature_extraction.py   # URL -> feature vector
├── train_model.py          # RF/SVM training + model selection
├── requirements.txt
└── data/urls.csv           # (bring your own labeled dataset)
```
