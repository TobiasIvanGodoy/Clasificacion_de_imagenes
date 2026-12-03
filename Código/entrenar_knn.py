# -*- coding: utf-8 -*-
"""
Grupo: Data2

Integrantes: Noelia Soledad Malisia 111/25
             Tobias Ivan Godoy      374/25
             Celeste Pérez Ben      383/05
"""

import duckdb as dd
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier as knn
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

letras = pd.read_csv("letras.csv")

#%%Selecciono el subset de datos solo con las muestras de Os y Ls

def completitud():
    subset = dd.sql('SELECT * FROM letras WHERE label == 14 OR label == 11;').df()
    print(subset['label'].value_counts())
    return subset


#%% Media 

def obtener_dif_media():
    solo_o = letras[letras.label == 14].drop(columns="label").mean().to_frame(name="O")
    solo_l = letras[letras.label == 11].drop(columns="label").mean().to_frame(name="L")
    
    solo_o['indice'] = solo_o.index
    solo_l['indice'] = solo_l.index
    
    integracion = dd.sql("""
                  SELECT t1.O, t2.*
                  FROM solo_o AS t1
                  INNER JOIN solo_l AS t2
                  ON t1.indice = t2.indice;
                  """).df()
                  
    integracion['diferencia'] = abs(integracion['O'] - integracion['L'])
    
    media = dd.sql("SELECT * FROM integracion ORDER BY diferencia DESC LIMIT 24;").df()
    return media

def obtener_dif_mediana():
    solo_o = letras[letras.label == 14].drop(columns="label").median().to_frame(name="O")
    solo_l = letras[letras.label == 11].drop(columns="label").median().to_frame(name="L")

    solo_o['indice'] = solo_o.index
    solo_l['indice'] = solo_l.index

    integracion = dd.sql("""
                  SELECT t1.O, t2.*
                  FROM solo_o AS t1
                  INNER JOIN solo_l AS t2
                  ON t1.indice = t2.indice;
                  """).df()
                  
    integracion['diferencia'] = abs(integracion['O'] - integracion['L'])

    mediana = dd.sql("SELECT * FROM integracion ORDER BY diferencia DESC LIMIT 24;").df()
    return mediana

def obtener_dif_moda(cant):
    solo_o = letras[letras.label == 14].drop(columns="label").mode().T.drop(columns= 1).rename(columns={0: 'O'})
    solo_l = letras[letras.label == 11].drop(columns="label").mode().T.rename(columns={0: 'L'})


    solo_o['indice'] = solo_o.index
    solo_l['indice'] = solo_l.index

    integracion = dd.sql("""
                  SELECT t1.O, t2.L, t1.indice
                  FROM solo_o AS t1
                  INNER JOIN solo_l AS t2
                  ON t1.indice = t2.indice;
                  """).df()

    integracion['diferencia'] = abs(integracion['O'] - integracion['L'])

    moda = dd.sql(f"SELECT * FROM integracion ORDER BY diferencia DESC LIMIT {cant};").df()
    return moda 

#%% 
    
def preparar_atributos(pixeles):
    mejores_pixeles = pixeles['indice'].tolist()

    return [mejores_pixeles[:3], mejores_pixeles[:7], mejores_pixeles[:21], mejores_pixeles[:24]]

#%%

def entrenar(X_train_full, X_test_full, y_train, y_test, lista_pixeles):

    matriz = []
    indice = []

    for columnas in lista_pixeles:

        X_train = X_train_full[columnas]
        X_test = X_test_full[columnas]
        actual = []

        for j in range(4, 45, 4):
            model = knn(n_neighbors=j)
            model.fit(X_train, y_train)
            actual.append(accuracy_score(y_test, model.predict(X_test)))

        matriz.append(actual)

    for k in range(4, 45, 4):
        indice.append(f'{k} vecinos')

    res = pd.DataFrame(
        matriz,
        index=['3 pixeles', '7 pixeles', '21 pixeles', '24 pixeles'],
        columns=indice
    ).T

    return res

#%%

def graficar_dif_vecinos(df, metodo):
    
    fig, ax = plt.subplots(figsize= (10,5))
    colores = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    
    for columna, col in zip(df.columns, colores):
        ax.plot(df.index, df[columna], marker='o', label=columna, color= col)
        
    ax.set_title(f'comparación de puntajes según la cantidad de vecinos ({metodo})', fontsize= 'medium')
    ax.set_ylabel('puntaje de precisión')
    plt.xticks(rotation=45)
    ax.legend() 
    plt.show()

#%% Picos

def mostrar_pico(X_train_full, X_test_full, y_train, y_test, pixeles, vecinos, rango, metodo, alturas, color):

    matriz = []
    mejores_pixeles = pixeles['indice'].tolist()

    for i in rango:

        columnas = mejores_pixeles[:i]
        X_train = X_train_full[columnas]
        X_test = X_test_full[columnas]

        model = knn(n_neighbors=vecinos)
        model.fit(X_train, y_train)

        matriz.append([i, accuracy_score(y_test, model.predict(X_test))])

    barras = pd.DataFrame(matriz, columns=['cant_pixeles', 'score'])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x=barras['cant_pixeles'], height=barras['score'],color=color)

    ax.set_title(f'comparación de puntajes por cantidad de pixeles para {vecinos} vecinos ({metodo})')
    ax.set_ylabel('puntaje')
    ax.set_xlabel('cantidad de pixeles')
    ax.set_ylim(alturas)

    plt.tight_layout()
    plt.show()

#%% modelos finales:
    
def generar_modelo(X_train_full, X_test_full, y_train, y_test, metodo, vecinos, pixeles, cant_pixeles):

    mejores_pixeles = pixeles['indice'].tolist()
    columnas = mejores_pixeles[:cant_pixeles]

    X_train = X_train_full[columnas]
    X_test = X_test_full[columnas]

    model = knn(n_neighbors=vecinos)
    model.fit(X_train, y_train)

    puntaje = accuracy_score(y_test, model.predict(X_test))

    print(f'''
          modelo entrenado.
          metodo: {metodo}
          vecinos: {vecinos}
          cantidad de pixeles: {cant_pixeles}
          precisión: {puntaje}
          ''')

    return model





