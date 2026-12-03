# -*- coding: utf-8 -*-
"""
Grupo: Data2

Integrantes: Noelia Soledad Malisia 111/25
             Tobias Ivan Godoy      374/25
             Celeste Pérez Ben      383/05
"""
from sklearn.model_selection import train_test_split
import entrenar_knn as ek
import Analisis_Exploratorio as ae
import Arbol_decision as ad
#%%Heat map con todas las letras combinadas
ae.heat_map_total()

#%%Heat map para las letras M y S
ae.heat_map_M_S()

#%%Heat map para las letras O y Q
ae.heat_map_O_Q()

#%%Heat map para la letra J
ae.heat_map_J()

#%%Distribución en el pixel 128 (M vs S)
ae.violinplot_pixel_128()

#%%Distribución en el pixel 492 (O vs Q)
ae.violinplot_pixel_492()

#%%Distribuición en el pixel 653 (O vs Q) 
ae.violinplot_pixel_653()

#%%###############################################################################################
######################################### EJERCICIO 2 ############################################
##################################################################################################
#%% Mostramos la completidud y guardamos el dataset filtrado para O y L

df = ek.completitud()

X_full = df.drop("label", axis=1)
y = df["label"]

#%% Preparamos los conjuntos de entrenamiento/test previos

X_train_full, X_test_full, y_train, y_test = train_test_split(
    X_full,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y)
#%% Probamos distintas métricas

media = ek.obtener_dif_media()
pixeles_media = ek.preparar_atributos(media)

mediana = ek.obtener_dif_mediana()
pixeles_mediana = ek.preparar_atributos(mediana)

moda = ek.obtener_dif_moda(24)
pixeles_moda = ek.preparar_atributos(moda)
 
#%% Entrenamos los modelos

entrenamiento_media = ek.entrenar(X_train_full, X_test_full, y_train, y_test, pixeles_media)

entrenamiento_mediana = ek.entrenar(X_train_full, X_test_full, y_train, y_test, pixeles_mediana)

entrenamiento_moda = ek.entrenar(X_train_full, X_test_full, y_train, y_test, pixeles_moda)

#%% Graficamos los resultados

ek.graficar_dif_vecinos(entrenamiento_media, 'media')

ek.graficar_dif_vecinos(entrenamiento_mediana, 'mediana')

ek.graficar_dif_vecinos(entrenamiento_moda, 'moda')

#%% Detección de picos en atributos:

ek.mostrar_pico(
    X_train_full, X_test_full, y_train, y_test, media, 4, range(14,24), 'media', (0.92, 0.97), '#4C72B0')

ek.mostrar_pico(X_train_full, X_test_full, y_train, y_test, mediana, 4, range(14,24),'mediana', (0.92, 0.97), '#DD8452')

ek.mostrar_pico(X_train_full, X_test_full, y_train, y_test, ek.obtener_dif_moda(30), 16, range(20,31), 'moda', (0.92, 0.97), '#55A868')

#%%

modelo1 = ek.generar_modelo(X_train_full, X_test_full, y_train, y_test, 'media', 4, media, 21)

modelo2 = ek.generar_modelo(X_train_full, X_test_full, y_train, y_test, 'mediana', 4, mediana, 20)

modelo3 = ek.generar_modelo(X_train_full, X_test_full, y_train, y_test, 'moda', 16, moda, 25)
#%%###############################################################################################
######################################### EJERCICIO 3 ############################################
##################################################################################################
#%% Cargamos los datos

X, y = ad.cargar_datos()

#%% 3.a Separamos el held-out

X_dev, X_held, y_dev, y_held = ad.separar_held_out(X, y)

#%% 3.b Ajuste incial del desarrollo

ad.evaluar_profundidades_dev(X_dev, y_dev)

#%% 3.c K- folding

mejor_profundidad = ad.kfold_profundidad(X_dev, y_dev)

#%% 3.d entrenamiento final del modelo 

arbol, y_pred_held = ad.entrenar_modelo_final(X_dev, y_dev, X_held, y_held, mejor_profundidad)

#%% Matriz de confusión
 
ad.graficar_matriz_confusion(y_held, y_pred_held)