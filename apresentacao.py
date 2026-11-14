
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

st.dataframe(
    indicadores[
        ["UF", "quantidade_IES", "media", "mediana"]
    ].sort_values("media", ascending=False),
    use_container_width=True,
    hide_index=True
)
