import os
import re
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")) # Raiz do projeto
DATA_DIR = os.path.join(BASE_DIR, "data")                                       # Pasta com dados
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")                                    # Pasta com dados brutos
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")                        # Pasta com dados processados

LINE_PATTERN = re.compile(r"^(?:Imported )?Line (\d+)")     # Cabeçalho do bloco: "Line 1" ou "Imported Line 1"
DATA_PATTERN = re.compile(r"^\d,\d{2}E[+-]\d{2};")          # Linha de dado: começa com número em notação científica (ex.: 5,00E-04;)
PA_PER_ATM = 101325                                         # 1 atm = 101325 Pa


def read_blocks(file_path):
    blocks = {}                                             # {número da Line: lista de linhas, cada uma com as colunas A a E em texto}
    current = None                                          # Line que está sendo lida no momento

    with open(file_path, encoding="iso-8859-1") as f:
        for text in f:
            header = LINE_PATTERN.match(text)
            if header:                                      # Achou um cabeçalho: abre um novo bloco
                current = int(header.group(1))
                blocks[current] = []
            elif current is not None and DATA_PATTERN.match(text):
                blocks[current].append(text.rstrip("\n").split(";")[:5])    # Só as colunas A a E; o resto é metadado

    return blocks

def extract_diameter_from_filename(file_name):
    extract_pattern = re.compile(r"d(\d)(?:_(\d))?")
    search = extract_pattern.search(file_name)              # Procura pelo padrão no nome do arquivo
    dgt1 = search.groups()[0]                               # Extrai o primeiro dígito do nome do arquivo

    if search.groups()[1] is not None:                      # Verifica se há um segundo dígito
        dgt2 = search.groups()[1]                           # Extrai o segundo dígito do nome do arquivo, se existir
    else:
        dgt2 = "0"                                          # Se não houver segundo dígito, define como "0"

    return ((int(dgt1) * 10 + int(dgt2))/10000)             # Calcula o diâmetro a partir dos dígitos extraídos

def read_pressure_unit(file_path):
    with open(file_path, encoding="iso-8859-1") as f:
        for text in f:
            match = re.search(r"Pressure \[ (\w+) \]", text)    # Lê a unidade no rótulo: "Pressure [ atm ]" ou "Pressure [ Pa ]"
            if match:
                return match.group(1)

    raise ValueError(f"Unidade de pressão não encontrada em {file_path}")

def convert_rows(rows):
    valid_rows = []                                         # Só linhas completas, com valores numéricos

    for row in rows:
        if "null" in row:                                   # Pressure ou Velocity sem valor: descarta a linha
            continue
        valid_rows.append([float(value.replace(",", ".")) for value in row])   # "5,00E-04" -> 0.0005

    return valid_rows

def create_database():
    files = sorted(os.listdir(RAW_DATA_DIR))                # sorted: ordem dos arquivos sempre igual
    all_rows = []                                           # Uma linha por ponto, de todos os arquivos

    for file_name in files:
        if file_name.endswith(".csv"):                                  # Ignora os Zone.Identifier
            file_path = os.path.join(RAW_DATA_DIR, file_name)           # Caminho completo do arquivo CSV
            diameter = extract_diameter_from_filename(file_name)        # D inicial (m), vindo do nome do arquivo
            simulation = os.path.splitext(file_name)[0]                 # Identificador da simulação: "d2_8"
            blocks = read_blocks(file_path)                             # Separa o arquivo em blocos (Lines)
            unit = read_pressure_unit(file_path)                        # "atm" ou "Pa"

            if unit not in ("atm", "Pa"):                               # Unidade nova: para em vez de misturar sem avisar
                raise ValueError(f"Unidade de pressão desconhecida em {file_name}: {unit}")

            for rows in blocks.values():
                for x, y, _, pressure, velocity in convert_rows(rows):  # "_" = Z, descartado (Y = r)
                    if unit == "Pa":
                        pressure = pressure / PA_PER_ATM                # Deixa tudo em atm
                    all_rows.append([simulation, diameter, x, y, pressure, velocity])

    df = pd.DataFrame(all_rows, columns=["simulation", "D_in", "X", "Y", "Pressure", "Velocity"])

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)                      # Cria data/processed se não existir
    df.to_csv(os.path.join(PROCESSED_DATA_DIR, "database.csv"), index=False)

    print(f"Linhas: {len(df)} | Simulações: {df['simulation'].nunique()} | NaN: {int(df.isna().sum().sum())}")
    print(df.describe().T[["min", "max"]])                              # Faixa de cada coluna, para conferir se está coerente
    return df

if __name__ == "__main__":
    create_database()                                                   # Chama a função para criar o banco de dados