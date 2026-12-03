# -*- coding: utf-8 -*-
"""
Clasificación Multiclase mediante Árboles de Decisión
"""

import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn import tree
import string


##################
# Cargar dataset
##################

def cargar_datos():
    df = pd.read_csv("letras.csv")
    X = df.drop("label", axis=1)
    y = df["label"]
    return X, y


######################################
# Separación held-out
######################################

def separar_held_out(X, y):
    return train_test_split(
        X, y,
        test_size=0.1,
        random_state=11,
        stratify=y
    )


######################################
# 3.b – Ajuste inicial en desarrollo
######################################

def evaluar_profundidades_dev(X_dev, y_dev):

    profundidades = range(1, 21)
    scores_dev = []

    for p in profundidades:
        arbol = tree.DecisionTreeClassifier(max_depth=p)
        arbol.fit(X_dev, y_dev)
        pred = arbol.predict(X_dev)
        acc = accuracy_score(y_dev, pred)
        scores_dev.append(acc)

    for i, e in enumerate(profundidades):
        print(f'Accuracy del modelo con profundidad = {e}: {scores_dev[i]:.4f}')

    plt.figure(figsize=(8, 5))
    plt.plot(profundidades, scores_dev, marker='o', linestyle='-', label='Gini')
    plt.xlabel("Profundidad del árbol")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Profundidad")
    plt.legend()
    plt.grid(True)
    plt.savefig("accuracy_modelo_desarrollo.jpg")
    plt.show()


######################################
# 3.c – K-Folding
######################################

def kfold_profundidad(X_dev, y_dev):

    profundidades = range(1, 11)
    nsplits = 5
    kf = KFold(n_splits=nsplits, shuffle=True)

    resultados_gini = np.zeros((nsplits, len(profundidades)))
    resultados_gini_train = np.zeros((nsplits, len(profundidades)))

    resultados_entrop = np.zeros((nsplits, len(profundidades)))
    resultados_entrop_train = np.zeros((nsplits, len(profundidades)))

    for i, (train_index, test_index) in enumerate(kf.split(X_dev)):

        kf_X_train, kf_X_test = X_dev.iloc[train_index], X_dev.iloc[test_index]
        kf_y_train, kf_y_test = y_dev.iloc[train_index], y_dev.iloc[test_index]

        for j, hmax in enumerate(profundidades):

            # Gini
            arbol_gini = tree.DecisionTreeClassifier(max_depth=hmax)
            arbol_gini.fit(kf_X_train, kf_y_train)

            resultados_gini_train[i, j] = accuracy_score(
                kf_y_train, arbol_gini.predict(kf_X_train)
            )
            resultados_gini[i, j] = accuracy_score(
                kf_y_test, arbol_gini.predict(kf_X_test)
            )

            # Entropía
            arbol_ent = tree.DecisionTreeClassifier(
                max_depth=hmax,
                criterion="entropy"
            )
            arbol_ent.fit(kf_X_train, kf_y_train)

            resultados_entrop_train[i, j] = accuracy_score(
                kf_y_train, arbol_ent.predict(kf_X_train)
            )
            resultados_entrop[i, j] = accuracy_score(
                kf_y_test, arbol_ent.predict(kf_X_test)
            )

    scores_promedio_gini = resultados_gini.mean(axis=0)
    scores_promedio_gini_train = resultados_gini_train.mean(axis=0)

    scores_promedio_entrop = resultados_entrop.mean(axis=0)
    scores_promedio_entrop_train = resultados_entrop_train.mean(axis=0)

    mejor_profundidad_entrop = profundidades[np.argmax(scores_promedio_entrop)]

    # gráfico
    plt.figure(figsize=(10, 6))

    plt.plot(profundidades, scores_promedio_gini_train,
             marker="o", linestyle="-", label="Gini - Train")
    plt.plot(profundidades, scores_promedio_gini,
             marker="o", linestyle="--", label="Gini - Test")

    plt.plot(profundidades, scores_promedio_entrop_train,
             marker="s", linestyle="-", label="Entropía - Train")
    plt.plot(profundidades, scores_promedio_entrop,
             marker="s", linestyle="--", label="Entropía - Test")

    plt.xlabel("Profundidad del árbol")
    plt.ylabel("Accuracy promedio")
    plt.title("Accuracy vs Profundidad\nTrain vs Test – Gini y Entropía")
    plt.legend()
    plt.grid(True)

    plt.savefig("accuracy_vs_profundidad_train_test_gini_entropia.jpg")
    plt.show()

    return mejor_profundidad_entrop


######################################
# 3.d – Entrenamiento final
######################################

def entrenar_modelo_final(X_dev, y_dev, X_held, y_held, profundidad):

    arbol = tree.DecisionTreeClassifier(
        max_depth=profundidad,
        criterion="entropy"
    )

    arbol.fit(X_dev, y_dev)

    print("Accuracy Dev:",
          accuracy_score(y_dev, arbol.predict(X_dev)))

    y_pred_held = arbol.predict(X_held)
    print("Accuracy Held-out:",
          accuracy_score(y_held, y_pred_held))

    return arbol, y_pred_held


################################
# Matriz de confusión
################################

def graficar_matriz_confusion(y_held, y_pred_held):

    cm = confusion_matrix(y_held, y_pred_held)
    labels_letras = list(string.ascii_uppercase)

    fig, ax = plt.subplots(figsize=(12, 12))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels_letras
    )

    disp.plot(ax=ax, cmap="Reds", values_format="d")

    ax.set_title("Matriz de confusión – Clasificación del held-out")
    ax.set_xlabel("Letra predicha")
    ax.set_ylabel("Letra real")

    plt.savefig("matriz_confusion.jpg")
    plt.show()

    conteo_por_letra = cm.sum(axis=1)

    for i, cant in enumerate(conteo_por_letra):
        print(f"Letra {string.ascii_uppercase[i]}: {cant} ejemplos en held-out")


