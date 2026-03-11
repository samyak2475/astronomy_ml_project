import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. Load dataset
data = pd.read_csv("../dataset/Stars.csv")

# 2. Select input features
X = data[["Temperature", "L", "R", "A_M"]]

# 3. Select target (what we want to predict)
y = data["Type"]

# 4. Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 5. Create the model
model = RandomForestClassifier()

# 6. Train the model
model.fit(X_train, y_train)

# 7. Save the trained model
pickle.dump(model, open("star_model.pkl", "wb"))

print("Model trained and saved successfully.")