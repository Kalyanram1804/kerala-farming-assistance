import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score

# Models
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

print("🌾 YIELD + SOIL MODEL WITH R2 & RAE")

# ================= RAE FUNCTION =================
def RAE(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true - np.mean(y_true)))

# ================= LOAD DATA =================
crop_df = pd.read_csv('datasets/crop_statistics.csv')
soil_df = pd.read_csv('datasets/soil_upgraded2.csv')

crop_df.columns = crop_df.columns.str.strip()
soil_df.columns = soil_df.columns.str.strip()

# =====================================================
# 🌱 YIELD MODEL
# =====================================================
print("\n📊 YIELD MODEL (R2 + RAE):\n")

crop_df_y = crop_df.copy()

# Clean data
crop_df_y = crop_df_y.dropna(subset=['District', 'Crop'])
crop_df_y['Area'] = crop_df_y['Area'].fillna(crop_df_y['Area'].median())
crop_df_y['Production'] = crop_df_y['Production'].fillna(crop_df_y['Production'].median())

# Year processing
year_col = 'Agriculture Year' if 'Agriculture Year' in crop_df_y.columns else 'Year'
crop_df_y[year_col] = crop_df_y[year_col].astype(str).str.extract(r'(\d{4})')[0]
crop_df_y[year_col] = crop_df_y[year_col].astype(float).fillna(2000).astype(int)

# Season logic
def get_season(y):
    if y % 3 == 0:
        return "Kharif"
    elif y % 3 == 1:
        return "Rabi"
    return "Whole Year"

crop_df_y['season'] = crop_df_y[year_col].apply(get_season)

# Yield calculation
crop_df_y['yield'] = crop_df_y['Production'] / (crop_df_y['Area'] + 1e-5)

# Encoding
le_district = LabelEncoder()
le_crop = LabelEncoder()
le_season = LabelEncoder()

crop_df_y['district_enc'] = le_district.fit_transform(crop_df_y['District'].astype(str))
crop_df_y['crop_enc'] = le_crop.fit_transform(crop_df_y['Crop'].astype(str))
crop_df_y['season_enc'] = le_season.fit_transform(crop_df_y['season'])

# Features
X_yield = crop_df_y[['district_enc', 'crop_enc', 'season_enc', 'Area']]
y_yield = crop_df_y['yield']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_yield, y_yield, test_size=0.2, random_state=42
)

# Models
reg_models = {
    "Random Forest": RandomForestRegressor(n_estimators=200),
    "Extra Trees": ExtraTreesRegressor(n_estimators=200),
    "Gradient Boosting": GradientBoostingRegressor(),
    "Decision Tree": DecisionTreeRegressor()
}

# Train & evaluate
for name, model in reg_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    rae = RAE(y_test, pred)

    print(f"{name}: R2 = {r2:.4f}, RAE = {rae:.4f}")


# =====================================================
# 🌿 SOIL MODEL
# =====================================================
print("\n📊 SOIL MODEL (R2 + RAE):\n")

features = [
    'Soil_pH','Soil_OrganicC','Soil_P','Soil_K',
    'Soil_Ca','Soil_Mg','Soil_Zn','Soil_Fe'
]

available = [f for f in features if f in soil_df.columns]
soil_df = soil_df.dropna(subset=available)

X_soil = soil_df[available]
y_soil = soil_df['soil_health_score']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_soil, y_soil, test_size=0.2, random_state=42
)

# Train & evaluate
for name, model in reg_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    rae = RAE(y_test, pred)

    print(f"{name}: R2 = {r2:.4f}, RAE = {rae:.4f}")

print("\n🎯 DONE")