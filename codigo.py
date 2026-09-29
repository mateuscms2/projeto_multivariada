# %% Importando pacotes e carregando o arquivo
import pandas as pd
import openpyxl

#Caminho e arquivo dos dados
arquivo = "C:/Users/mateu/OneDrive/Desktop/projeto_multivariada/indicadores_trajetoria_es_2020_2024/indicadores_trajetoria_educacao_superior_2020_2024.xlsx"

#Carregando o arquivo em Excel, sem o cabeçalho
dados = pd.read_excel(arquivo, header=None) ; dados

# %% Retirando linhas desnecessárias (são imagens apenas para deixar a planilha do excel mais bonita)
dados = dados.iloc[8:] ; dados

# %% Transformando a primeira linha em nomes das colunas
dados.columns = dados.iloc[0]

#Removendo a primeira linha, que agora já foi usada como cabeçalho
dados = dados.iloc[1:].reset_index(drop=True) ; dados

# %% Essa parte a gente sempre deixa por último, só para ir salvando
# e visualizando melhor, caso queira
novo_arquivo = "C:/Users/mateu/OneDrive/Desktop/projeto_multivariada/dados_tratados.xlsx"

dados.to_excel(novo_arquivo, index=False)

# %%
