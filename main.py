# Step 1: Libraries import karo
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 2: Data banao (example data, baad mein apna real data CSV se load karna)
data = {
    "temperature": [18, 22, 25, 28, 30, 32, 35, 20, 24, 27],
    "humidity":    [60, 55, 50, 45, 40, 38, 30, 58, 52, 47],
    "rainfall":    [5, 3, 2, 1, 0, 0, 0, 4, 2, 1],
    "water_need":  [3.2, 4.0, 4.6, 5.2, 5.8, 6.1, 6.9, 3.6, 4.4, 5.0],
}
df = pd.DataFrame(data)

# Step 3: Input (X) aur output (y) alag karo
X = df[["temperature", "humidity", "rainfall"]]
y = df["water_need"]

# Step 4: Train aur test mein divide karo
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Model train karo
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Prediction aur result check karo
predictions = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 score:", r2_score(y_test, predictions))

# Step 7: Naye din ke liye prediction
new_day = pd.DataFrame([[29, 42, 0]], columns=["temperature", "humidity", "rainfall"])
print("Predicted water need (mm/day):", model.predict(new_day)[0])
