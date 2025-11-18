from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# -----------------------------------------------------
# 1. CREATE DATASET (200 instances) - PAKISTAN/STUDENT FOCUSED
# -----------------------------------------------------

np.random.seed(42)
data = {
    'Age': np.random.randint(18, 30, 200),
    'Education Level': np.random.choice(['Intermediate', 'Bachelors', 'Masters', 'PhD', 'Diploma'], 200, p=[0.3, 0.4, 0.2, 0.05, 0.05]),
    'University': np.random.choice(['NUST', 'LUMS', 'UET', 'PU', 'FAST', 'COMSATS', 'IBA', 'Other'], 200),
    'Field of Study': np.random.choice(['Computer Science', 'Engineering', 'Business', 'Medical', 'Arts', 'Social Sciences'], 200),
    'City': np.random.choice(['Lahore', 'Karachi', 'Islamabad', 'Rawalpindi', 'Faisalabad', 'Peshawar', 'Quetta'], 200),
    'Part Time Job': np.random.choice(['Yes', 'No'], 200, p=[0.4, 0.6]),
    'Family Income': np.random.choice(['<50K PKR', '50K-100K PKR', '100K-200K PKR', '>200K PKR'], 200),
    'Study Hours Per Week': np.random.randint(10, 50, 200),
    'CGPA': np.round(np.random.uniform(2.0, 4.0, 200), 2),
    'Hostel': np.random.choice(['Yes', 'No'], 200, p=[0.3, 0.7]),
    'Scholarship': np.random.choice(['Yes', 'No'], 200, p=[0.25, 0.75]),
    'Extracurricular': np.random.choice(['High', 'Medium', 'Low'], 200),
    'Academic Performance': np.random.choice(['Excellent', 'Good', 'Average', 'Poor'], 200)
}

df = pd.DataFrame(data)

# -----------------------------------------------------
# 2. ENCODING + TRAIN/TEST SPLIT
# -----------------------------------------------------

X = df.drop('Academic Performance', axis=1)
y = df['Academic Performance']

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_encoded = encoder.fit_transform(X)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_encoded, test_size=0.4, random_state=42)

# -----------------------------------------------------
# 3. TRAIN KNN MODEL
# -----------------------------------------------------

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# -----------------------------------------------------
# 4. EVALUATION METRICS
# -----------------------------------------------------

pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, pred)
cm = confusion_matrix(y_test, pred)
cr = classification_report(y_test, pred)

# Save metrics
with open("metrics.txt", "w") as f:
    f.write("K-Nearest Neighbors Model - Student Performance Prediction\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Model Accuracy: {accuracy:.4f}\n\n")
    f.write("Confusion Matrix:\n" + str(cm) + "\n\n")
    f.write("Classification Report:\n" + cr)

# -----------------------------------------------------
# 5. CREATE GRAPH
# -----------------------------------------------------

plt.figure(figsize=(6, 4))
plt.bar(['KNN Accuracy'], [accuracy], color='#2E8B57')
plt.title("KNN Model Accuracy")
plt.ylabel("Accuracy Score")
plt.ylim(0, 1)
plt.grid(axis='y', alpha=0.3)
plt.savefig("static/accuracy_graph.png")
plt.close()

# -----------------------------------------------------
# 6. SAVE MODEL + ENCODERS
# -----------------------------------------------------

joblib.dump(knn, 'knn_model.pkl')
joblib.dump(encoder, 'encoder.pkl')
joblib.dump(label_encoder, 'label.pkl')

print("KNN Model, metrics, and graph generated!")

# -----------------------------------------------------
# 7. FLASK ROUTES
# -----------------------------------------------------

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get form data
    age = request.form['age']
    education_level = request.form['education_level']
    university = request.form['university']
    field_of_study = request.form['field_of_study']
    city = request.form['city']
    part_time_job = request.form['part_time_job']
    family_income = request.form['family_income']
    study_hours = request.form['study_hours']
    cgpa = request.form['cgpa']
    hostel = request.form['hostel']
    scholarship = request.form['scholarship']
    extracurricular = request.form['extracurricular']

    # Load model and make prediction
    model = joblib.load('knn_model.pkl')
    encoder = joblib.load('encoder.pkl')
    label = joblib.load('label.pkl')

    new_data = pd.DataFrame([[age, education_level, university, field_of_study, city,
                              part_time_job, family_income, study_hours, cgpa, hostel,
                              scholarship, extracurricular]],
                            columns=['Age', 'Education Level', 'University', 'Field of Study',
                                     'City', 'Part Time Job', 'Family Income', 'Study Hours Per Week',
                                     'CGPA', 'Hostel', 'Scholarship', 'Extracurricular'])

    new_encoded = encoder.transform(new_data)
    prediction = model.predict(new_encoded)
    result = label.inverse_transform(prediction)[0]

    return render_template('result.html', 
                         result=result,
                         accuracy=f"{accuracy:.4f}")

@app.route('/metrics')
def metrics():
    text = open("metrics.txt", "r").read()
    return render_template("metrics.html", metrics=text)

@app.route('/graph')
def graph():
    return render_template("graph.html", img="accuracy_graph.png")

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)