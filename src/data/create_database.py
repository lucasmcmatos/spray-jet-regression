import os                           # Manipulação de caminhos e diretórios
import pandas as pd                 # Estrutura de dados tabular
import numpy as np                  # Operações numéricas
import csv                          # Leitura e escrita de arquivos CSV
import matplotlib.pyplot as plt     # Visualização de dados

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # Raiz do projeto
DATA_DIR = os.path.join(BASE_DIR, "data")                                        # Pasta com dados

def load_dataset (file_path):
    """
    Carrega um dataset CSV em um DataFrame do pandas.

    Args:
        file_path (str): Caminho para o arquivo CSV.

    Returns:
        pd.DataFrame: DataFrame contendo os dados do CSV.
    """
    try:
        df = pd.read_csv(file_path, sep=";", encoding="iso-8859-1")    # Carrega o arquivo CSV em um DataFrame, usando ";" como separador e codificação "iso-8859-1"
        return df
        
    except Exception as e:
        print(f"Erro ao carregar o dataset: {e}")
        return None

first = load_dataset(os.path.join(DATA_DIR, "raw","d2_8.csv"))

first.hist(bins=50, figsize=(20,15))  # Cria histogramas para cada coluna do DataFrame com 50 bins e tamanho de figura 20x15
plt.show()  # Exibe os histogramas