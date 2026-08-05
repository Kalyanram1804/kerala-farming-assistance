import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Models
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

print("🌾 CROP MODEL - ALGORITHM COMPARISON")

# ================= LOAD =================
df = pd.read_csv('datasets/crop_statistics.csv')
df.columns = df.columns.str.strip()

# ================= CLEAN =================
df = df.dropna(subset=['District', 'Crop', 'Productivity'])

# Use productivity as yield feature
df['yield'] = df['Productivity']

# ================= ENCODING =================
le_district = LabelEncoder()
le_crop = LabelEncoder()

df['district_enc'] = le_district.fit_transform(df['District'].astype(str))
df['crop_enc'] = le_crop.fit_transform(df['Crop'].astype(str))

# ================= FEATURES =================
X = df[['district_enc', 'Area', 'yield']]
y = df['crop_enc']

# 🔥 HANDLE NaN
X['Area'] = X['Area'].fillna(X['Area'].median())
X['yield'] = X['yield'].fillna(X['yield'].median())
X = X.fillna(0)

# ================= SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================= MODELS =================
models = {
    "Random Forest": RandomForestClassifier(n_estimators=300),
    "Extra Trees": ExtraTreesClassifier(n_estimators=200),
    "Gradient Boosting": GradientBoostingClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=2000)
}

scores = {}

print("\n📊 Accuracy Results:\n")

# ================= TRAIN =================
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    scores[name] = acc

    print(f"{name}: {acc:.4f}")

# ================= BAR GRAPH =================
plt.figure()
plt.bar(scores.keys(), scores.values())
plt.title("Crop Model Algorithm Comparison")
plt.xlabel("Algorithms")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.show()