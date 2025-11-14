from pymine import DecisionTreeClassifier
from pymine.utils import train_test_split
import pandas as pd

iris = pd.read_csv("tests/Iris.csv")
X = iris.drop(columns=["Id", "Species"]).values.tolist()
y = iris["Species"].tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y)

clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)
preds = clf.predict(X_test)

print("Predictions:", preds)
