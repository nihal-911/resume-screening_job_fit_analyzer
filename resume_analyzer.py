"""
AI-Based Resume Screening & Job Fit Analyzer
============================================
Authors : Nihal (23241A3245) & Praneeth (23241A3246)
Guide   : Dr. M. Kiran Kumar | Ms. P. Lakshmi Sruthi
Dept    : Data Science, GRIET, Hyderabad - 2025-2026

Run:
    pip install flask scikit-learn pandas numpy
    python resume_analyzer.py
Then open:  http://localhost:5000
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score

# ─────────────────────────────────────────────
# 1. DATASET  (56 instances)
# ─────────────────────────────────────────────
np.random.seed(42)

def make_dataset(n=56):
    data = {
        "technical_skills" : np.random.randint(3, 11, n),
        "education_level"  : np.random.choice(["UG","PG"], n, p=[0.75,0.25]),
        "num_projects"     : np.random.randint(0, 6, n),
        "certifications"   : np.random.randint(0, 4, n),
        "internship_exp"   : np.random.randint(0, 2, n),
        "cgpa"             : np.round(np.random.uniform(5.0, 10.0, n), 2),
        "communication"    : np.random.randint(3, 11, n),
        "domain_knowledge" : np.random.randint(3, 11, n),
    }
    df = pd.DataFrame(data)
    score = (
        df["technical_skills"] * 0.25 +
        df["cgpa"]             * 0.20 +
        df["num_projects"]     * 0.15 +
        df["certifications"]   * 0.15 +
        df["internship_exp"]   * 0.10 +
        df["communication"]    * 0.10 +
        df["domain_knowledge"] * 0.05
    )
    df["job_fit"] = np.where(score >= 5.5, "Approved", "Rejected")
    return df

df = make_dataset()

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
df_proc = df.copy()
le_edu    = LabelEncoder()
le_target = LabelEncoder()

df_proc["education_level"] = le_edu.fit_transform(df_proc["education_level"])
y = le_target.fit_transform(df_proc["job_fit"])
X = df_proc.drop(columns=["job_fit"])

imputer = SimpleImputer(strategy="mean")
X_imp = imputer.fit_transform(X)
X = pd.DataFrame(X_imp, columns=X.columns)

# ─────────────────────────────────────────────
# 3. TRAIN MODELS (10-fold CV)
# ─────────────────────────────────────────────
j48 = DecisionTreeClassifier(criterion="entropy", random_state=42)
nb  = GaussianNB()
cv  = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

scoring = {
    "accuracy" : "accuracy",
    "precision": "precision",
    "recall"   : "recall",
    "f1"       : "f1",
    "roc_auc"  : "roc_auc",
}

def get_cv_metrics(model, label):
    res    = cross_validate(model, X, y, cv=cv, scoring=scoring)
    y_pred = cross_val_predict(model, X, y, cv=cv)
    kappa  = cohen_kappa_score(y, y_pred)
    return {
        "model"    : label,
        "accuracy" : round(res["test_accuracy"].mean() * 100, 2),
        "precision": round(res["test_precision"].mean() * 100, 2),
        "recall"   : round(res["test_recall"].mean()    * 100, 2),
        "f1"       : round(res["test_f1"].mean()        * 100, 2),
        "roc_auc"  : round(res["test_roc_auc"].mean()   * 100, 2),
        "kappa"    : round(kappa * 100, 2),
    }

print("[Training] Running 10-fold cross-validation...")
j48_metrics = get_cv_metrics(j48, "J48 (Decision Tree)")
nb_metrics  = get_cv_metrics(nb,  "Naive Bayes")
print(f"  J48 Accuracy : {j48_metrics['accuracy']}%")
print(f"  NB  Accuracy : {nb_metrics['accuracy']}%")

# Fit on full data for prediction
j48.fit(X, y)
nb.fit(X, y)

# J48 decision tree rules (depth=5 for readability)
j48_small = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=42)
j48_small.fit(X, y)
tree_rules = export_text(j48_small, feature_names=list(X.columns))

dataset_sample = df.head(10).to_dict(orient="records")

# ─────────────────────────────────────────────
# 4. IMPROVEMENT STEPS GENERATOR
# ─────────────────────────────────────────────
def generate_steps(inp, prediction):
    steps = []
    ts   = float(inp["technical_skills"])
    cgpa = float(inp["cgpa"])
    proj = float(inp["num_projects"])
    cert = float(inp["certifications"])
    intn = float(inp["internship_exp"])
    comm = float(inp["communication"])
    domn = float(inp["domain_knowledge"])

    if prediction == "Rejected":
        steps.append({"priority":"urgent","area":"Overall Profile",
            "action":"Your profile needs strengthening. Focus on URGENT steps first, then re-analyze in 30 days.",
            "resources":"Use this analyzer to track progress over time"})

    if ts < 4:
        steps.append({"priority":"urgent","area":"Technical Skills",
            "action":"Learn Python, SQL & one ML/Web framework immediately.",
            "resources":"Coursera, NPTEL (free), freeCodeCamp, Kaggle"})
    elif ts < 7:
        steps.append({"priority":"improve","area":"Technical Skills",
            "action":"Add Cloud (AWS/GCP), Docker or a specialized ML/NLP skill.",
            "resources":"AWS Free Tier, Google Cloud Skills Boost, Hugging Face"})
    else:
        steps.append({"priority":"good","area":"Technical Skills",
            "action":"Maintain & deepen your skills with advanced projects.",
            "resources":"Research papers, open-source contributions, Kaggle competitions"})

    if cgpa < 6.5:
        steps.append({"priority":"urgent","area":"CGPA / Academic Performance",
            "action":"CGPA below 6.5 is filtered by most companies. Prioritize academics now.",
            "resources":"Attend all classes, form study groups, consult faculty regularly"})
    elif cgpa < 8.0:
        steps.append({"priority":"improve","area":"CGPA / Academic Performance",
            "action":"Push CGPA above 8.0 to pass filters for top-tier companies.",
            "resources":"Revise weak subjects, attempt internal exams seriously"})
    else:
        steps.append({"priority":"good","area":"CGPA / Academic Performance",
            "action":"Excellent CGPA. Highlight it prominently on your resume.",
            "resources":"Mention semester rank if applicable"})

    if proj < 2:
        steps.append({"priority":"urgent","area":"Projects",
            "action":"Build at least 2-3 real projects and host them on GitHub.",
            "resources":"GitHub, Kaggle notebooks, personal portfolio site"})
    elif proj < 4:
        steps.append({"priority":"improve","area":"Projects",
            "action":"Add a capstone or open-source contribution for credibility.",
            "resources":"GitHub open source, IEEE/ACM student projects"})
    else:
        steps.append({"priority":"good","area":"Projects",
            "action":"Strong project count. Add a README and live demo to each.",
            "resources":"GitHub Pages, Streamlit, Render for free hosting"})

    if cert == 0:
        steps.append({"priority":"urgent","area":"Certifications",
            "action":"Earn at least 1-2 industry certifications this month.",
            "resources":"NPTEL (free), Coursera, Google Digital Garage, AWS Cloud Practitioner"})
    elif cert < 3:
        steps.append({"priority":"improve","area":"Certifications",
            "action":"3+ certifications signal commitment to recruiters.",
            "resources":"LinkedIn Learning, Udemy, domain-specific courses"})
    else:
        steps.append({"priority":"good","area":"Certifications",
            "action":"Well certified! Link certifications with dates on your resume.",
            "resources":"Add badge links to your LinkedIn profile"})

    if intn == 0:
        steps.append({"priority":"urgent","area":"Internship Experience",
            "action":"Apply to internships immediately — even 1 month counts.",
            "resources":"Internshala, LinkedIn Jobs, Indeed, company portals"})
    else:
        steps.append({"priority":"good","area":"Internship Experience",
            "action":"Quantify your contributions (e.g., reduced load time by 30%).",
            "resources":"Update LinkedIn, request a recommendation letter"})

    if comm < 6:
        steps.append({"priority":"improve","area":"Communication Skills",
            "action":"Practice mock interviews and public speaking regularly.",
            "resources":"Toastmasters, Interview Buddy, YouTube mock interviews"})
    else:
        steps.append({"priority":"good","area":"Communication Skills",
            "action":"Good communication. Practice concise technical explanations.",
            "resources":"Record yourself explaining a project in under 2 minutes"})

    if domn < 6:
        steps.append({"priority":"improve","area":"Domain Knowledge",
            "action":"Read industry blogs and follow domain leaders on LinkedIn.",
            "resources":"Medium, Towards Data Science, IEEE Xplore, ArXiv"})
    else:
        steps.append({"priority":"good","area":"Domain Knowledge",
            "action":"Strong domain knowledge. Write a blog or mini paper.",
            "resources":"ResearchGate, Google Scholar, Medium"})

    return steps

# ─────────────────────────────────────────────
# 5. FLASK API
# ─────────────────────────────────────────────
app = Flask(__name__, static_folder=".")

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/api/dataset")
def api_dataset():
    return jsonify({
        "sample"  : dataset_sample,
        "total"   : len(df),
        "approved": int((df["job_fit"] == "Approved").sum()),
        "rejected": int((df["job_fit"] == "Rejected").sum()),
    })

@app.route("/api/model_performance")
def api_model_performance():
    return jsonify({
        "j48"       : j48_metrics,
        "nb"        : nb_metrics,
        "tree_rules": tree_rules,
    })

@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.json
    try:
        edu_encoded = le_edu.transform([body["education_level"].upper()])[0]
    except ValueError:
        edu_encoded = 0

    candidate = pd.DataFrame([{
        "technical_skills" : float(body["technical_skills"]),
        "education_level"  : float(edu_encoded),
        "num_projects"     : float(body["num_projects"]),
        "certifications"   : float(body["certifications"]),
        "internship_exp"   : float(body["internship_exp"]),
        "cgpa"             : float(body["cgpa"]),
        "communication"    : float(body["communication"]),
        "domain_knowledge" : float(body["domain_knowledge"]),
    }])
    candidate_imp = pd.DataFrame(imputer.transform(candidate), columns=candidate.columns)

    nb_pred    = le_target.inverse_transform(nb.predict(candidate_imp))[0]
    nb_proba   = nb.predict_proba(candidate_imp)[0]
    j48_pred   = le_target.inverse_transform(j48.predict(candidate_imp))[0]
    j48_proba  = j48.predict_proba(candidate_imp)[0]
    classes    = list(le_target.classes_)

    pa_nb  = round(float(nb_proba[classes.index("Approved")])  * 100, 2)
    pr_nb  = round(float(nb_proba[classes.index("Rejected")])  * 100, 2)
    pa_j48 = round(float(j48_proba[classes.index("Approved")]) * 100, 2)
    pr_j48 = round(float(j48_proba[classes.index("Rejected")]) * 100, 2)

    return jsonify({
        "nb_prediction"     : nb_pred,
        "nb_prob_approved"  : pa_nb,
        "nb_prob_rejected"  : pr_nb,
        "j48_prediction"    : j48_pred,
        "j48_prob_approved" : pa_j48,
        "j48_prob_rejected" : pr_j48,
        "improvement_steps" : generate_steps(body, nb_pred),
    })

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  AI-Based Resume Screening & Job Fit Analyzer")
    print("  GRIET | Nihal & Praneeth | 2025-26")
    print("="*55)
    print(f"  Dataset  : {len(df)} instances loaded")
    print(f"  J48 Acc  : {j48_metrics['accuracy']}%")
    print(f"  NB  Acc  : {nb_metrics['accuracy']}%")
    print("\n  Open browser at:  http://localhost:5000\n")
    app.run(debug=False, port=5000)
