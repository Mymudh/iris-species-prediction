import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, confusion_matrix


data = load_iris()

df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target
df["species"] = df["target"].apply(lambda x: data.target_names[x])

print("\nFirst 5 Rows:\n", df.head())


plt.figure()
for species in df["species"].unique():
    subset = df[df["species"] == species]
    plt.scatter(subset["sepal length (cm)"], subset["petal length (cm)"], label=species)

plt.title("Sepal vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.legend()
plt.show()


df.hist(figsize=(8,6))
plt.suptitle("Feature Distribution")
plt.show()


plt.figure()
plt.plot(df["sepal length (cm)"], label="Sepal Length")
plt.plot(df["petal length (cm)"], label="Petal Length")
plt.title("Feature Line Graph")
plt.legend()
plt.show()


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

for species in df["species"].unique():
    subset = df[df["species"] == species]
    ax.scatter(
        subset["sepal length (cm)"],
        subset["sepal width (cm)"],
        subset["petal length (cm)"],
        label=species
    )

ax.set_title("3D Iris Visualization")
ax.set_xlabel("Sepal Length")
ax.set_ylabel("Sepal Width")
ax.set_zlabel("Petal Length")
ax.legend()
plt.show()


X = df.drop(["target", "species"], axis=1)
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)



models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "Logistic Regression": LogisticRegression()
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    results[name] = acc

    print(f"\n{name} Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))


plt.figure()
plt.bar(results.keys(), results.values())
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=20)
plt.ylabel("Accuracy")
plt.show()


plt.figure()
plt.plot(list(results.keys()), list(results.values()), marker='o')
plt.title("Accuracy Line Graph")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.show()


print("\nEnter flower details for prediction:")

sepal_length = float(input("Sepal Length: "))
sepal_width = float(input("Sepal Width: "))
petal_length = float(input("Petal Length: "))
petal_width = float(input("Petal Width: "))

user_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
user_data_scaled = scaler.transform(user_data)

best_model = models["Random Forest"]
prediction = best_model.predict(user_data_scaled)

print("\nPredicted Flower:", data.target_names[prediction[0]])