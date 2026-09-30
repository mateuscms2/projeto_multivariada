# %% Importando pacotes e carregando o arquivo
import pandas as pd
import openpyxl

<<<<<<< HEAD
# %%Caminho e arquivo dos dados
arquivo = "dados/indicadores_trajetoria_educacao_superior_2020_2024.xlsx"

#%%Carregando o arquivo em Excel, sem o cabeçalho
=======
#Caminho e arquivo dos dados
arquivo = "C:/Users/mateu/OneDrive/Desktop/projeto_multivariada/indicadores_trajetoria_es_2020_2024/indicadores_trajetoria_educacao_superior_2020_2024.xlsx"

#Carregando o arquivo em Excel, sem o cabeçalho
>>>>>>> origin/main
dados = pd.read_excel(arquivo, header=None) ; dados

# %% Retirando linhas desnecessárias (são imagens apenas para deixar a planilha do excel mais bonita)
dados = dados.iloc[8:] ; dados

# %% Transformando a primeira linha em nomes das colunas
dados.columns = dados.iloc[0]

#%%Removendo a primeira linha, que agora já foi usada como cabeçalho
dados = dados.iloc[1:].reset_index(drop=True) ; dados

# %%
# Filtrando apenas o curso de Nutrição
dados_nutricao = dados[
    dados["NO_CURSO"].astype(str).str.strip().str.upper() == "NUTRIÇÃO"
].copy()

# Filtrando instituições públicas federais, estaduais e municipais
dados_nutricao = dados_nutricao[
    dados_nutricao["TP_CATEGORIA_ADMINISTRATIVA"].isin([1, 2, 3])
].copy()

# Filtrando ano de ingresso e ano de referência
dados_nutricao = dados_nutricao[
    (dados_nutricao["NU_ANO_INGRESSO"] == 2020) &
    (dados_nutricao["NU_ANO_REFERENCIA"] == 2024)
].copy()

#%% Identificando IES que aparecem mais de uma vez
duplicadas_ies = dados_nutricao[
    dados_nutricao["CO_IES"].duplicated(keep=False)
].sort_values(["CO_IES", "NO_IES"])

# %% Verificando se as IES repetidas possuem municípios diferentes
verificacao_municipios = (
    duplicadas_ies
    .groupby(["CO_IES", "NO_IES"])
    .agg(
        quantidade_cursos=("CO_CURSO", "nunique"),
        quantidade_municipios=("CO_MUNICIPIO", "nunique"),
        municipios=("CO_MUNICIPIO", lambda x: list(x.unique()))
    )
    .reset_index()
)

print(verificacao_municipios)

# %% Essa parte a gente sempre deixa por último, só para ir salvando
# e visualizando melhor, caso queira
novo_arquivo = "dados/dados_tratados.xlsx"

dados.to_excel(novo_arquivo, index=False)

# %%
