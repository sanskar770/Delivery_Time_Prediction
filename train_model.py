import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
data = pd.read_csv("Food_Delivery_Times.csv")
data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")
numerical_features = [
    "distance_km",
    "preparation_time_min",
    "courier_experience_yrs"
]
categorical_features = [
    "time_of_day",
    "weather",
    "traffic_level",
    "vehicle_type"
]
target = "delivery_time_min"
X = data[numerical_features + categorical_features]
y = data[target]
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("pca", PCA(n_components=0.95, random_state=42)),
    ("model", RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        random_state=42
    ))
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)

joblib.dump(pipeline, "model_pipeline.pkl")

print("✅ Model trained & saved successfully")
