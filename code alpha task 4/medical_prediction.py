
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Option 1: Load from URL (Auto-downloads!)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 
           'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = pd.read_csv(url, names=columns)

# Split features and labels
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest (No scaling needed for tree-based models!)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"✅ Diabetes Prediction Accuracy: {accuracy * 100:.2f}%")

# Feature importance (which factors matter most?)
feature_importance = pd.DataFrame({
    'Feature': columns[:-1],
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n🔑 Most Important Factors:")
print(feature_importance)