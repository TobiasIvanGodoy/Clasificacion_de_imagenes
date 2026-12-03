# -*- coding: utf-8 -*-
"""
Grupo: Data2

Integrantes: Noelia Soledad Malisia 111/25
             Tobias Ivan Godoy      374/25
             Celeste Pérez Ben      383/05
"""

#%% Imports
import duckdb as dd
import numpy as np
import pandas as pd
import seaborn as sns

#%% Carga de Datos
data = pd.read_csv('TP02-EnglishTypeAlphabet.csv')

letras = data.drop('label', axis=1)

#%%Graficos de Analisis Exploratorio
#%% Heat Map de todas las letras combinadas

def heat_map_total():
    
    total = letras.sum()
    
    total = pd.DataFrame(total)
    
    
    consultaSQL = """
                    SELECT "0"/26416 AS moda
                    FROM total
                  """
    
    total = dd.query(consultaSQL).df()
    
    
    img = np.array(total).reshape((28,28))
    
    hm_completo = sns.heatmap(img, vmax = 255)
    hm_completo.set(title='Moda de todos los grises', xlabel= 'Pixel', ylabel='Pixel')
    return hm_completo


#%% Heat Map de la moda de las letras M y S

def heat_map_M_S():
    consultaSQL = """
                    SELECT *
                    FROM data
                    WHERE label = 12
                  """
    
    letras_M = dd.query(consultaSQL).df()
    
    letras_M = letras_M.drop('label', axis=1)
    
    letras_M = letras_M.sum()
    
    letras_M = pd.DataFrame(letras_M)
    
    consultaSQL = """
                    SELECT "0"/1016 AS moda
                    FROM letras_M
                  """
    
    letras_M = dd.query(consultaSQL).df()
    
    consultaSQL = """
                    SELECT *
                    FROM data
                    WHERE label = 18
                  """
    
    letras_S = dd.query(consultaSQL).df()
    
    letras_S = letras_S.drop('label', axis=1)
    
    letras_S = letras_S.sum()
    
    letras_S = pd.DataFrame(letras_S)
    
    consultaSQL = """
                    SELECT "0"/1016 AS moda
                    FROM letras_S
                  """
    
    letras_S = dd.query(consultaSQL).df()
    
    result = letras_M.sub(letras_S)
    
    
    img = np.array(result).reshape((28,28))
    
    
    hm_letras_MS = sns.heatmap(img, vmax = 255)
    hm_letras_MS.set(title='Moda de M - Moda de S', xlabel= 'Pixel', ylabel='Pixel')

    return hm_letras_MS

#%% Heat Map de la moda de las letras O y Q

def heat_map_O_Q():
    
    consultaSQL = """
                    SELECT *
                    FROM data
                    WHERE label = 14
                  """
    
    letras_O = dd.query(consultaSQL).df()
    
    letras_O = letras_O.drop('label', axis=1)
    
    letras_O = letras_O.sum()
    
    letras_O = pd.DataFrame(letras_O)
    
    consultaSQL = """
                    SELECT "0"/1016 AS moda
                    FROM letras_O
                  """
    
    letras_O = dd.query(consultaSQL).df()
    
    consultaSQL = """
                    SELECT *
                    FROM data
                    WHERE label = 16
                  """
    
    letras_Q = dd.query(consultaSQL).df()
    
    letras_Q = letras_Q.drop('label', axis=1)
    
    letras_Q = letras_Q.sum()
    
    letras_Q = pd.DataFrame(letras_Q)
    
    consultaSQL = """
                    SELECT "0"/1016 AS moda
                    FROM letras_Q
                  """
    
    letras_Q = dd.query(consultaSQL).df()
    
    result = letras_O.sub(letras_Q)
    
    img = np.array(result).reshape((28,28))
    
    hm_letras_OQ = sns.heatmap(img, vmax = 255)
    hm_letras_OQ.set(title='Moda de O - Moda de Q', xlabel= 'Pixel', ylabel='Pixel')

    return hm_letras_OQ

#%% Heat Map de la letra J

def heat_map_J():
    
    consultaSQL = """
                    SELECT *
                    FROM data
                    WHERE label = 9
                  """
    
    letras_J = dd.query(consultaSQL).df()
    
    letras_J = letras_J.drop('label', axis=1)
    
    letras_J = letras_J.sum()
    
    letras_J = pd.DataFrame(letras_J)
    
    consultaSQL = """
                    SELECT "0"/1016 AS moda
                    FROM letras_J
                  """
    
    letras_J = dd.query(consultaSQL).df()
    
    img = np.array(letras_J).reshape((28,28))
    
    hm_letras_J = sns.heatmap(img, vmax = 255)
    hm_letras_J.set(title='Moda de todos los grises letra J', xlabel= 'Pixel', ylabel='Pixel')

    return hm_letras_J

#%%ViolinPlot M y S en el pixel 128
    
def violinplot_pixel_128():

    consultaSQL = """
                    SELECT label, "pixel 128" AS pixel
                    FROM data
                    WHERE label IN (12,18)
                  """
    
    pixel_128 = dd.query(consultaSQL).df()
    
    pixel_128['label'] = pixel_128['label'].astype(str)

    pixel_128.loc[pixel_128['label'] == '12','label'] = 'M'
    pixel_128.loc[pixel_128['label'] == '18','label'] = 'S'
    
    
    
    
    pixel_128_g = sns.violinplot(pixel_128, x = 'label', y = 'pixel')
    pixel_128_g.set(title = 'Presencia de color en el pixel 128',xlabel = 'Letra',ylabel = 'Color del pixel', ybound= (0,255))

    return pixel_128_g

#%%ViolinPlot O y Q en el pixel 492

def violinplot_pixel_492():
    consultaSQL = """
                    SELECT label, "pixel 492" AS pixel
                    FROM data
                    WHERE label IN (14,16)
                    """

    pixel_492 = dd.query(consultaSQL).df()
    
    pixel_492['label'] = pixel_492['label'].astype(str)
    
    pixel_492.loc[pixel_492['label'] == '14','label'] = 'O'
    pixel_492.loc[pixel_492['label'] == '16','label'] = 'Q'
    
    
    pixel_492_g = sns.violinplot(pixel_492, x = 'label', y = 'pixel')
    pixel_492_g.set(title = 'Presencia de color en el pixel 492',xlabel = 'Letra',ylabel = 'Color del pixel', ybound= (0,255))

    return pixel_492_g

#%%ViolinPlot O y Q en el pixel 653

def violinplot_pixel_653():
    consultaSQL = """
                    SELECT label, "pixel 653" AS pixel
                    FROM data
                    WHERE label IN (14,16)
                    """

    pixel_653 = dd.query(consultaSQL).df()
    
    pixel_653['label'] = pixel_653['label'].astype(str)
    
    pixel_653.loc[pixel_653['label'] == '14','label'] = 'O'
    pixel_653.loc[pixel_653['label'] == '16','label'] = 'Q'
    
    
    pixel_653_g = sns.violinplot(pixel_653, x = 'label', y = 'pixel')
    pixel_653_g.set(title = 'Presencia de color en el pixel 653',xlabel = 'Letra',ylabel = 'Color del pixel', ybound= (0,255))

    return pixel_653_g
