import os                       
import re
import pandas as pd             
import numpy as np              
import csv                      
import matplotlib.pyplot as plt 

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")) # Raiz do projeto
DATA_DIR = os.path.join(BASE_DIR, "data")                                       # Pasta com dados
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")                                    # Pasta com dados brutos

def load_dataset (file_path):
    try:
        df = pd.read_csv(file_path, sep=";", encoding="iso-8859-1")    # Carrega o arquivo CSV em um DataFrame, usando ";" como separador e codificação "iso-8859-1"
        return df
        
    except Exception as e:
        print(f"Error: {e}")
        return None

def extract_diameter_from_filename(file_name):
    extract_pattern = re.compile(r"d(\d)(?:_(\d))?")
    search = extract_pattern.search(file_name)              # Procura pelo padrão no nome do arquivo
    dgt1 = search.groups()[0]                               # Extrai o primeiro dígito do nome do arquivo

    if search.groups()[1] is not None:                      # Verifica se há um segundo dígito
        dgt2 = search.groups()[1]                           # Extrai o segundo dígito do nome do arquivo, se existir
    else:
        dgt2 = "0"                                          # Se não houver segundo dígito, define como "0"

    return ((int(dgt1) * 10 + int(dgt2))/10000)             # Calcula o diâmetro a partir dos dígitos extraídos

def create_database():
    files = os.listdir(RAW_DATA_DIR) 

    for i in range(0, len(files)): 
        if files[i].endswith(".csv"):                                   # Verifica se o arquivo é um CSV
            file_name = files[i]                                        # Nome do arquivo CSV
            file_path = os.path.join(RAW_DATA_DIR, file_name)           # Caminho completo do arquivo CSV
            diameter = extract_diameter_from_filename(file_name)        # Extrai o diâmetro do nome do arquivo
            df = load_dataset(file_path)                                # Carrega o dataset

            if df is not None:
                print(f"Dataset do arquivo {file_name} carregado com sucesso! Diâmetro: {diameter} metros.\n")  # Mensagem de sucesso
            else:
                print(f"Falha ao carregar o dataset {file_name}")       # Mensagem de falha

if __name__ == "__main__":
    create_database()                                                   # Chama a função para criar o banco de dados