
import streamlit as st
import pandas as pd
import plotly.express as px
import geobr

# -----------------------------------------
# 1. Configuração da página
# -----------------------------------------

st.set_page_config(
    page_title="Desempenho das IES",
    page_icon="🎓",
    layout="wide"
)

st.title("Desempenho das Instituições de Ensino Superior")
st.write("Análise dos componentes principais por unidade federativa.")

# -----------------------------------------
# 2. Carregamento dos dados
# -----------------------------------------

@st.cache_data
def carregar_dados():
    df = pd.read_csv(
        "escores_mapa.csv",
        encoding="utf-8-sig"
    )

    return df

dados = carregar_dados()

# Remover observações sem UF ou escore
dados = dados.dropna(subset=["UF", "PC1"])

# Extrair nome da instituição
dados["NOME_IES"] = (
    dados["IES_MUNICIPIO"]
    .str.replace(r"-\d{7}-T\d+$", "", regex=True)
)

# -----------------------------------------
# 3. Filtros
# -----------------------------------------

col1, col2 = st.columns(2)

with col1:
    categorias = sorted(
        dados["TP_CATEGORIA_ADMINISTRATIVA"].unique()
    )

    categoria = st.selectbox(
        "Categoria administrativa",
        categorias
    )

with col2:
    componentes = ["PC1", "PC2", "PC3", "PC4", "PC5"]

    componente = st.selectbox(
        "Componente principal",
        componentes
    )

# Filtrar categoria selecionada
dados_filtrados = dados[
    dados["TP_CATEGORIA_ADMINISTRATIVA"] == categoria
].copy()

# -----------------------------------------
# 4. Indicadores por UF
# -----------------------------------------

indicadores = (
    dados_filtrados.groupby("UF")
    .agg(
        media=(componente, "mean"),
        mediana=(componente, "median"),
        quantidade_IES=(componente, "count"),
        instituicoes=(
            "NOME_IES",
            lambda x: "<br>".join(x)
        )
    )
    .reset_index()
)

# -----------------------------------------
# 5. Carregar geometria dos estados
# -----------------------------------------

@st.cache_data
def carregar_estados():
    return geobr.read_state(year=2020)

estados = carregar_estados()

# -----------------------------------------
# 6. Construção do mapa
# -----------------------------------------

fig = px.choropleth(
    indicadores,
    geojson=estados.__geo_interface__,
    locations="UF",
    featureidkey="properties.abbrev_state",
    color="media",
    custom_data=[
        "quantidade_IES",
        "mediana",
        "instituicoes"
    ],
    color_continuous_scale="RdBu",
    range_color=(
        dados["PC1"].min(),
        dados["PC1"].max()
    ) if componente == "PC1" else (
        dados[componente].min(),
        dados[componente].max()
    ),
    color_continuous_midpoint=0
)

# Informações exibidas ao passar o mouse
fig.update_traces(
    hovertemplate=(
        "<b>UF: %{location}</b><br><br>"
        "Média: %{z:.3f}<br>"
        "Mediana: %{customdata[1]:.3f}<br>"
        "Quantidade de IES: %{customdata[0]}<br><br>"
        "<b>Instituições:</b><br>"
        "%{customdata[2]}"
        "<extra></extra>"
    )
)

fig.update_geos(
    fitbounds="geojson",
    visible=False
)

fig.update_layout(
    title=f"Distribuição de {componente} por UF",
    height=650,
    coloraxis_colorbar_title=componente
)

# -----------------------------------------
# 7. Exibir mapa no Streamlit
# -----------------------------------------

st.plotly_chart(
    fig,
    use_container_width=True
)

# -----------------------------------------
# 8. Tabela complementar
# -----------------------------------------

st.subheader("Indicadores por unidade federativa")

st.subheader(f"Escores do {componente} por unidade federativa")

st.caption(
    f"O escore é a pontuação de cada IES no {componente}, obtida pela "
    "Análise de Componentes Principais a partir das variáveis padronizadas "
    "(TAP, TCA, TDA, TCAN e TADA). Valores acima de 0 estão acima da média "
    "geral e abaixo de 0, abaixo dela. A tabela mostra a média e a mediana "
    "dos escores das IES de cada UF na categoria selecionada."
)

st.dataframe(
    indicadores[
        ["UF", "quantidade_IES", "media", "mediana"]
    ].sort_values("media", ascending=False),
    use_container_width=True,
    hide_index=True
)

# -----------------------------------------
# 9. Boxplots das variáveis analisadas
# -----------------------------------------

import plotly.graph_objects as go
from plotly.subplots import make_subplots

variaveis_box = ["TAP", "TCA", "TDA", "TCAN", "TADA"]

@st.cache_data
def carregar_boxplot():
    # Arquivo gerado no notebook analise_multivariada.ipynb
    return pd.read_csv("dados_boxplot.csv", encoding="utf-8-sig")

dados_box = dados.copy()

# Se o escores_mapa.csv não tiver as variáveis, busca no dados_boxplot.csv
if not all(v in dados_box.columns for v in variaveis_box):
    dados_box = dados_box.merge(
        carregar_boxplot(),
        on="IES_MUNICIPIO",
        how="left"
    )

for v in variaveis_box:
    dados_box[v] = pd.to_numeric(dados_box[v], errors="coerce")

st.subheader("Boxplots das variáveis analisadas")

ies_opcoes = sorted(dados_box["NOME_IES"].dropna().unique())

ies_busca = st.selectbox(
    "Pesquisar instituição de ensino (digite para filtrar)",
    options=ies_opcoes,
    index=None,
    placeholder="Digite o nome da instituição"
)

fig_box = make_subplots(
    rows=1,
    cols=len(variaveis_box),
    subplot_titles=variaveis_box
)

for i, v in enumerate(variaveis_box, start=1):
    d = dados_box.dropna(subset=[v])

    # Boxplot com todos os pontos (cada ponto = uma IES)
    fig_box.add_trace(
        go.Box(
            x=[v] * len(d),
            y=d[v],
            name=v,
            boxpoints="all",
            jitter=0.5,
            pointpos=0,
            marker=dict(color="rgba(70,110,160,0.55)", size=5),
            line=dict(color="#3b5b82"),
            text=d["IES_MUNICIPIO"],
            hovertemplate="%{text}<br>" + v + ": %{y:.2f}<extra></extra>",
            showlegend=False
        ),
        row=1,
        col=i
    )

    # Ponto destacado da instituição pesquisada
    if ies_busca:
        sel = d[d["NOME_IES"] == ies_busca]

        fig_box.add_trace(
            go.Scatter(
                x=[v] * len(sel),
                y=sel[v],
                mode="markers",
                marker=dict(
                    color="red",
                    size=14,
                    symbol="star",
                    line=dict(color="black", width=1.5)
                ),
                text=sel["IES_MUNICIPIO"],
                hovertemplate="<b>%{text}</b><br>" + v + ": %{y:.2f}<extra></extra>",
                showlegend=False
            ),
            row=1,
            col=i
        )

fig_box.update_layout(
    height=500,
    title="Distribuição das variáveis por instituição"
)

st.plotly_chart(
    fig_box,
    use_container_width=True
)
