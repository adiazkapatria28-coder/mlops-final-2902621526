import pandas as pd
import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

def load_data():
  PATH = './archive (1)/ai4i2020.csv'
  dataset = pd.read_csv(PATH)
  drop_features = ['UDI', 'Product ID', 'Type', 'Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
  target_feature = "Machine failure"
  x = dataset.drop(columns=drop_features)
  y = dataset[target_feature]
  return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

def train_model(X_train, y_train):
  config = {
          'n_estimators': 50,
          'max_depth': 10,
          'random_state': 42
          }
  model = RandomForestClassifier(**config)
  model.fit(X_train, y_train)
  return model

if __name__== "__main__":
  X_train, X_test, y_train, y_test = load_data()
  model = train_model(X_train, y_train)
  prediction = model.predict(X_test)
  accuracy = accuracy_score(y_test, prediction)
  f1Score = f1_score(y_test, prediction)
  print(f"Accuracy: {accuracy}")
  print(f"F1-Score: {f1Score}")
  joblib.dump(model, "model.joblib")
  with open("metrics.json", "w") as f:
    json.dump({"accuracy": round(accuracy, 4)}, f)
    json.dump({"f1-score": round(f1Score, 4)}, f)
