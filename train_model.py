

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error



data = pd.read_csv("C:\\Users\\Chirag\\OneDrive\\Desktop\\cropproject\\crop_training_dataset.csv")



X = data[['N','P','K','temperature','humidity','ph','rainfall']]



y_crop = data['crop']

y_yield = data['yield']



X_train, X_test, y_crop_train, y_crop_test = train_test_split(
    X, y_crop, test_size=0.2, random_state=42
)

X_train,X_test, y_yield_train, y_yield_test = train_test_split(
    X, y_yield, test_size=0.2, random_state=42
)



crop_model = RandomForestClassifier(n_estimators=200, random_state=42)

crop_model.fit(X_train, y_crop_train)

y_crop_pred = crop_model.predict(X_test)

accuracy = accuracy_score(y_crop_test, y_crop_pred)

print("Crop Recommendation Model Accuracy:", accuracy)

# Save model
joblib.dump(crop_model, "crop_model.pkl")

print("crop_model.pkl saved successfully")


yield_model = RandomForestRegressor(n_estimators=200, random_state=42)

yield_model.fit(X_train, y_yield_train)

y_yield_pred = yield_model.predict(X_test)

mse = mean_squared_error(y_yield_test, y_yield_pred)

print("Yield Prediction Model MSE:", mse)

# Save model
joblib.dump(yield_model, "yield_model.pkl")

print("yield_model.pkl saved successfully")

print("Training Completed Successfully")


