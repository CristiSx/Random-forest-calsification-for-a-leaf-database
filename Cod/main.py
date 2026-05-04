import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg') 

import seaborn as sns

data = pd.read_csv('./leaf/leaf.csv')

X = data.iloc[:, 2:]
y = data.iloc[:, 0]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


inbag_values = [0.25, 0.4, 0.6, 0.75, 0.9]
feature_values = ['sqrt', 0.1, 0.5, 0.8, 0.9, 1.0]

best_acc = 0
best_params = None

worst_acc = 1
worst_params = None

for inbag in inbag_values:
    for feat in feature_values:
        
        model = RandomForestClassifier(
            n_estimators=10,     
            bootstrap=True,
            max_samples=inbag,   
            max_features=feat,   
            random_state=56
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        print(f"inbag={inbag}, features={feat}, accuracy={acc}")

        if acc < worst_acc:
            worst_acc = acc
            worst_params = (inbag, feat)
        if acc > best_acc:
            best_acc = acc
            best_params = (inbag, feat)

print("\nrezultat final:")
print("acuratete =", best_acc)
print("bag-uri =", best_params[0])
print("dimensiuni intr-un nond =", best_params[1])
print("cea mai slaba acuratete =", worst_acc)
print("parametrii pentru cea mai slaba acuratete =", worst_params)

model = RandomForestClassifier(
            n_estimators=10,     
            max_samples=best_params[0],   
            max_features=best_params[1],   
            random_state=56
        )

model.fit(X_train, y_train)
best_pred = model.predict(X_test)

labels = np.unique(y)


cm = confusion_matrix(y_test, best_pred , labels=labels)
plt.figure(figsize=(12, 10))

sns.heatmap(
    cm,
    cmap='Blues',
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Clasa prezisa")
plt.ylabel("Clasa reala")
plt.title("Matrice de confuzie - toate clasele")

plt.savefig("heatmap_complet.png", dpi=300, bbox_inches='tight')
plt.close()
