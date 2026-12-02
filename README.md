# 🩺 MediMatch AI: Personalized Medicine Recommendation System

**Zidio Development internship project (Month 2).** A machine learning web app that predicts the most likely disease from a patient's symptoms and recommends medicines, precautions, diet and lifestyle tips, personalised to the patient's age, gender, pregnancy status, allergies and symptom duration.

**🌐 Live app:** https://medimatch-ai-medicine-recommender.streamlit.app/

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Janhavi-Amberkar/Personalized-Medicine-Recommendation-System/blob/main/notebooks/Medicine_Recommendation_System_Model_Building.ipynb)

> ⚠️ **Disclaimer:** Educational project only. It is not a medical diagnosis or prescription. Always consult a qualified doctor.

![Symptom checker](reports/screenshots/3_result.png)

## ✨ Features
| Area | What it does |
|---|---|
| 🔐 Login & roles | Sign up / login with salted password hashes. Roles: **User**, **Analyst**, **Admin** |
| 🔍 Symptom checker | Pick symptoms + age, gender, duration, allergies, pregnancy → top 3 conditions with confidence |
| 🎯 Personalisation | Risk level (Low / Moderate / High / Emergency), severity score, specialist, age/pregnancy/allergy notes |
| 💊 Medicine finder | NLP search and "similar medicines" over 1,100+ medicines (stemming + CountVectorizer + cosine similarity) |
| 📊 Analytics dashboard | Filterable charts of the dataset and our new columns, plus live usage and trending conditions |
| 🤖 Model performance | Comparison of 5 models, confusion matrix, feature importance |
| 📄 PDF report | One-click personalised health report |
| 🛡️ Admin panel | User list, role changes, activity log |

## 📦 Dataset and our new columns
**Source:** public *Medicine Recommendation System Dataset* (Kaggle, Noor Saeed): 4,920 records, 41 diseases, 132 symptoms, plus description, precautions, medications, diet and workout tables. A public 1,000-drug catalogue (`medicine.csv`) is used for the NLP recommender.

**Columns we added** (saved in `data/processed/medical_dataset_enriched.csv`):

| Column | How it is made |
|---|---|
| `Symptom_Count` | number of symptoms per patient |
| `Severity_Score` | sum of clinical severity weights (1 to 7) of the patient's symptoms |
| `Severity_Level` | Mild (≤15) / Moderate (16 to 30) / Severe (>30) |
| `Patient_Age`, `Age_Group` | *synthetic* age from a realistic range per disease, grouped Child / Young Adult / Adult / Senior |
| `Gender` | *synthetic* |
| `Specialist`, `Contagious`, `Urgency` | disease-level knowledge curated by our team |

**Data fixes:** cleaned inconsistent disease names across files, and corrected an error in `medications.csv` where 21 rows held the medicines of the next disease (for example *Heart attack* listed varicose vein treatments).

## 🤖 Models
Duplicates are removed **before** the train/test split (4,920 rows → 304 unique patterns) so the test set never contains rows the model has seen. 5-fold cross validation, plus a robustness test that hides half of each test patient's symptoms.

| Model | Test accuracy | CV accuracy | Robustness (half symptoms hidden) |
|---|---|---|---|
| **RandomForest** ✅ | 100% | 100% | 89.1% |
| KNeighbors | 100% | 100% | 89.1% |
| SVC (linear) | 100% | 100% | 77.2% |
| MultinomialNB | 95.7% | 97.7% | 91.3% |
| GradientBoosting | 83.7% | 81.2% | 62.0% |

RandomForest is selected: top accuracy, joint-best robustness among the 100% models, and it explains which symptoms mattered.

**Recommendation engine:** tags (disease, description, symptoms, reason) → NLTK Porter stemming → `CountVectorizer` → cosine similarity.

## 🗂️ Project structure
```
├── app.py                      # Streamlit web app
├── utils/auth.py               # login, sign up, roles, activity log
├── utils/pdf_report.py         # PDF health report (fpdf2)
├── notebooks/Medicine_Recommendation_System_Model_Building.ipynb   # Colab notebook (data → EDA → models → pickles)
├── data/raw/                   # original public files
├── data/processed/             # enriched dataset with our new columns
├── models/                     # best_model.pkl, encoder.pkl, medicine_db.pkl, recommender.pkl
├── reports/                    # charts, model comparison, sample PDF, screenshots
├── requirements.txt
└── .streamlit/config.toml      # theme colours
```

## ▶️ Run it
**Notebook:** click *Open in Colab* above and choose *Runtime → Run all*. It downloads the data, trains every model and saves the pickle files.

**Web app locally:**
```bash
pip install -r requirements.txt
streamlit run app.py
```
Demo logins: `demo / demo123` (User), `analyst / analyst123` (Analyst), `admin / admin123` (Admin).

> On Streamlit Community Cloud, new sign-ups and the activity log reset when the app restarts (the cloud disk is temporary).

## 🛠️ Tech stack
Python · Pandas · NumPy · scikit-learn · NLTK · Matplotlib · Seaborn · Plotly · Streamlit · fpdf2 · Pickle · GitHub · Streamlit Community Cloud
