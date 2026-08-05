import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, r2_score, confusion_matrix, ConfusionMatrixDisplay

# Models
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

print("🌾 FINAL ACCURACY (CROP + YIELD + SOIL)")

# ================= LOAD =================
crop_df = pd.read_csv('datasets/crop_statistics.csv')
soil_df = pd.read_csv('datasets/soil_upgraded2.csv')

crop_df.columns = crop_df.columns.str.strip()
soil_df.columns = soil_df.columns.str.strip()

# =====================================================
# 🌱 YIELD MODEL
# =====================================================
print("\n📊 YIELD MODEL (R2):\n")

crop_df_y = crop_df.copy()

crop_df_y = crop_df_y.dropna(subset=['District', 'Crop'])
crop_df_y['Area'] = crop_df_y['Area'].fillna(crop_df_y['Area'].median())
crop_df_y['Production'] = crop_df_y['Production'].fillna(crop_df_y['Production'].median())

year_col = 'Agriculture Year' if 'Agriculture Year' in crop_df_y.columns else 'Year'
crop_df_y[year_col] = crop_df_y[year_col].astype(str).str.extract(r'(\d{4})')[0]
crop_df_y[year_col] = crop_df_y[year_col].astype(float).fillna(2000).astype(int)

def get_season(y):
    if y % 3 == 0:
        return "Kharif"
    elif y % 3 == 1:
        return "Rabi"
    return "Whole Year"

crop_df_y['season'] = crop_df_y[year_col].apply(get_season)

crop_df_y['yield'] = crop_df_y['Production'] / (crop_df_y['Area'] + 1e-5)

le_district_y = LabelEncoder()
le_crop_y = LabelEncoder()
le_season_y = LabelEncoder()

crop_df_y['district_enc'] = le_district_y.fit_transform(crop_df_y['District'].astype(str))
crop_df_y['crop_enc'] = le_crop_y.fit_transform(crop_df_y['Crop'].astype(str))
crop_df_y['season_enc'] = le_season_y.fit_transform(crop_df_y['season'])

X_yield = crop_df_y[['district_enc', 'crop_enc', 'season_enc', 'Area']]
y_yield = crop_df_y['yield']

X_train, X_test, y_train, y_test = train_test_split(
    X_yield, y_yield, test_size=0.2, random_state=42
)

reg_models = {
    "Random Forest": RandomForestRegressor(n_estimators=200),
    "Extra Trees": ExtraTreesRegressor(n_estimators=200),
    "Gradient Boosting": GradientBoostingRegressor(),
    "Decision Tree": DecisionTreeRegressor()
}

yield_scores = {}

for name, model in reg_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    score = r2_score(y_test, pred)
    yield_scores[name] = score
    print(f"{name}: {score:.4f}")

# 🔥 Yield Graph
plt.figure()
plt.bar(yield_scores.keys(), yield_scores.values())
plt.title("Yield Model Comparison (R2 Score)")
plt.xlabel("Models")
plt.ylabel("R2 Score")
plt.xticks(rotation=20)
plt.show()


# =====================================================
# 🌾 CROP MODEL
# =====================================================
print("\n📊 CROP MODEL:\n")

crop_df_c = crop_df.copy()
crop_df_c = crop_df_c.dropna(subset=['District', 'Crop', 'Productivity'])
crop_df_c['yield'] = crop_df_c['Productivity']

le_district = LabelEncoder()
le_crop = LabelEncoder()

crop_df_c['district_enc'] = le_district.fit_transform(crop_df_c['District'].astype(str))
crop_df_c['crop_enc'] = le_crop.fit_transform(crop_df_c['Crop'].astype(str))

X_crop = crop_df_c[['district_enc', 'Area', 'yield']]
y_crop = crop_df_c['crop_enc']

X_train, X_test, y_train, y_test = train_test_split(
    X_crop, y_crop, test_size=0.2, random_state=42
)

crop_model = RandomForestClassifier(n_estimators=300, random_state=42)
crop_model.fit(X_train, y_train)

pred = crop_model.predict(X_test)
acc = accuracy_score(y_test, pred)

print("Crop Accuracy:", round(acc, 4))

# 🔥 Confusion Matrix
cm = confusion_matrix(y_test, pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Crop Model Confusion Matrix")
plt.show()

# 🔥 Accuracy Graph
plt.figure()
plt.bar(["Crop Model"], [acc])
plt.title("Crop Model Accuracy")
plt.ylabel("Accuracy")
plt.show()


# =====================================================
# 🌿 SOIL MODEL
# =====================================================
print("\n📊 SOIL MODEL:\n")

features = [
    'Soil_pH','Soil_OrganicC','Soil_P','Soil_K',
    'Soil_Ca','Soil_Mg','Soil_Zn','Soil_Fe'
]

available = [f for f in features if f in soil_df.columns]
soil_df = soil_df.dropna(subset=available)

X_soil = soil_df[available]
y_soil = soil_df['soil_health_score']

X_train, X_test, y_train, y_test = train_test_split(
    X_soil, y_soil, test_size=0.2, random_state=42
)

soil_scores = {}

for name, model in reg_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    score = r2_score(y_test, pred)
    soil_scores[name] = score
    print(f"{name}: {score:.4f}")

# 🔥 Soil Graph
plt.figure()
plt.bar(soil_scores.keys(), soil_scores.values())
plt.title("Soil Model Comparison (R2 Score)")
plt.xlabel("Models")
plt.ylabel("R2 Score")
plt.xticks(rotation=20)
plt.show()

print("\n🎯 DONE")