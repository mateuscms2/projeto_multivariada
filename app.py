"""
Dashboard de desempenho das Instituições de Ensino Superior (IES)
=================================================================
Como executar:   streamlit run app.py
Como estender:   escreva uma função `pagina_xxx(df, ctx)` e registre-a no
                 dicionário PAGINAS (no fim do arquivo). Ela já aparece no menu
                 lateral e recebe os dados com os filtros globais aplicados.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, cut_tree, dendrogram, cophenet
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt
import import_ipynb
import seaborn as sns

# =============================================================================
# 1. Configuração geral
# =============================================================================
st.set_page_config(page_title="Desempenho das IES", page_icon="🎓", layout="wide")

ARQUIVO_DADOS = "escores_mapa.csv"
ARQUIVO_GEOJSON = "estados_brasil.geojson"
ARQUIVO_VARIAVEIS = "dados_tratados.xlsx"
ARQUIVO_COORDENADAS = "municipios_ies.csv"
ARQUIVO_BOXPLOT = "dados_boxplot.csv"
VARIAVEIS_BOX = ["TAP", "TCA", "TDA", "TCAN", "TADA"]
PCS = ["PC1", "PC2"]

CATEGORIAS = {
    1: "Pública federal", 2: "Pública estadual", 3: "Pública municipal",
    4: "Privada com fins lucrativos", 5: "Privada sem fins lucrativos",
    6: "Privada - particular", 7: "Especial",
}
REGIOES = {
    **dict.fromkeys(["AC", "AP", "AM", "PA", "RO", "RR", "TO"], "Norte"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Nordeste"),
    **dict.fromkeys(["DF", "GO", "MT", "MS"], "Centro-Oeste"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Sudeste"),
    **dict.fromkeys(["PR", "RS", "SC"], "Sul"),
}
PALETA = ["#0F766E", "#E07A1F", "#3B5BDB", "#C2255C", "#7048E8",
          "#5C940D", "#0C8599", "#B08968", "#495057", "#E03131"]
COR_NEUTRA = "#94A3B8"
ESCALA = "RdBu"  # divergente, centrada em zero
CFG_PLOT = {"displaylogo": False}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea {
    font-family: 'Public Sans', system-ui, sans-serif !important;
}
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px;}
[data-testid="stSidebar"] {border-right: 1px solid #E3E8EF;}
.marca {font-size: 1.25rem; font-weight: 700; line-height: 1.2; color: #1B2A41;}
.marca small {display:block; font-weight: 400; font-size: .82rem; color: #64748B; margin-top:.25rem;}
.titulo-pagina {font-size: 1.9rem; font-weight: 700; margin: 0; color: #1B2A41;}
.sub-pagina {color: #64748B; margin: .2rem 0 1.4rem 0;}
.kpi {border-left: 3px solid #0F766E; padding: .15rem 0 .15rem .85rem; margin-bottom: .6rem;}
.kpi-v {font-size: 1.75rem; font-weight: 700; line-height: 1.15; color: #1B2A41;}
.kpi-l {font-size: .88rem; color: #475569; font-weight: 500;}
.kpi-s {font-size: .78rem; color: #94A3B8;}
button[data-baseweb="tab"] {font-weight: 500;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =============================================================================
# 2. Dados
# =============================================================================
@st.cache_data(show_spinner="Carregando dados…")
def carregar_dados(caminho: str) -> tuple[pd.DataFrame, list[str]]:
    pasta = Path(__file__).resolve().parent
    arquivo = pasta / caminho
    if not arquivo.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {arquivo}")
    df = pd.read_csv(arquivo, encoding="utf-8-sig")
    df["UF"] = df["UF"].astype(str).str.strip().str.upper()
    df = df.dropna(subset=["UF", "PC1", "PC2"]).copy()
    df["NOME_IES"] = df["IES_MUNICIPIO"].astype(str).str.replace(
        r"-\d{7}-T\d+$", "", regex=True
    ).str.strip()
    df["CO_MUNICIPIO"] = pd.to_numeric(
        df["IES_MUNICIPIO"].str.extract(r"-(\d{7})-T\d+$")[0], errors="coerce"
    ).astype("Int64")

    extras_path = pasta / ARQUIVO_VARIAVEIS
    if extras_path.exists():
        extras = pd.read_excel(extras_path)
        extras = extras.drop_duplicates("IES_MUNICIPIO")
        extras = extras[[c for c in extras.columns if c not in df.columns or c == "IES_MUNICIPIO"]]
        df = df.merge(extras, on="IES_MUNICIPIO", how="left", suffixes=("", "_DADO"))

    coord_path = pasta / ARQUIVO_COORDENADAS
    if coord_path.exists():
        coords = pd.read_csv(coord_path, encoding="utf-8-sig")
        coords["codigo_ibge"] = pd.to_numeric(coords["codigo_ibge"], errors="coerce").astype("Int64")
        df = df.merge(coords, left_on="CO_MUNICIPIO", right_on="codigo_ibge", how="left")

    df["CATEGORIA"] = df["TP_CATEGORIA_ADMINISTRATIVA"].map(lambda v: CATEGORIAS.get(v, str(v)))
    df["REGIAO"] = df["UF"].map(REGIOES).fillna("Outras")
    return df, PCS.copy()


@st.cache_data(show_spinner="Carregando mapa…")
def carregar_geojson() -> dict:
    caminho = Path(__file__).resolve().parent / ARQUIVO_GEOJSON
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    return json.loads(caminho.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Carregando variáveis…")
def carregar_boxplot() -> pd.DataFrame:
    caminho = Path(__file__).resolve().parent / ARQUIVO_BOXPLOT
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    box = pd.read_csv(caminho, encoding="utf-8-sig")
    box["IES_MUNICIPIO"] = box["IES_MUNICIPIO"].astype(str).str.strip()
    return box.drop_duplicates("IES_MUNICIPIO")


@dataclass
class Contexto:
    comp: str             # componente principal escolhido na barra lateral
    pcs: list[str]        # todos os componentes disponíveis
    geojson: dict         # geometria dos estados


# =============================================================================
# 3. Utilitários de interface
# =============================================================================
def cabecalho(titulo: str, subtitulo: str = "") -> None:
    st.markdown(f'<p class="titulo-pagina">{titulo}</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="sub-pagina">{subtitulo}</p>', unsafe_allow_html=True)


def kpi(rotulo: str, valor: str, ajuda: str = "") -> None:
    st.markdown(
        f'<div class="kpi"><div class="kpi-v">{valor}</div>'
        f'<div class="kpi-l">{rotulo}</div><div class="kpi-s">{ajuda}</div></div>',
        unsafe_allow_html=True,
    )


def fmt(x: float, casas: int = 3) -> str:
    return "—" if pd.isna(x) else f"{x:.{casas}f}"


def estilizar(fig: go.Figure, altura: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=altura,
        font=dict(family="Public Sans, sans-serif", size=13, color="#1B2A41"),
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(title=None, orientation="h", y=-0.15),
    )
    return fig


def mostrar(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, key=key, width="stretch", config=CFG_PLOT)


def lista_html(nomes, limite: int = 8) -> str:
    nomes = list(nomes)
    txt = "<br>".join(f"• {n[:55]}" for n in nomes[:limite])
    if len(nomes) > limite:
        txt += f"<br>… e mais {len(nomes) - limite}"
    return txt


def indicadores_uf(df: pd.DataFrame, comp: str) -> pd.DataFrame:
    d = df.dropna(subset=[comp])
    if d.empty:
        return pd.DataFrame(columns=["UF", "media", "mediana", "desvio", "n", "instituicoes"])
    ind = d.groupby("UF").agg(
        media=(comp, "mean"), mediana=(comp, "median"),
        desvio=(comp, "std"), n=(comp, "size"),
    )
    ind["instituicoes"] = d.groupby("UF")["NOME_IES"].apply(lista_html)
    return ind.reset_index()


def config_colunas(df: pd.DataFrame, pcs: list[str], destaque: str) -> dict:
    cfg = {
        "NOME_IES": st.column_config.TextColumn("Instituição", width="large"),
        "CATEGORIA": st.column_config.TextColumn("Categoria"),
    }
    for pc in pcs:
        if pc not in df.columns:
            continue
        if pc == destaque and df[pc].notna().any():
            cfg[pc] = st.column_config.ProgressColumn(
                pc, format="%.3f", min_value=float(df[pc].min()), max_value=float(df[pc].max()),
            )
        else:
            cfg[pc] = st.column_config.NumberColumn(pc, format="%.3f")
    return cfg


# =============================================================================
# 4. Mapa
# =============================================================================
def figura_mapa(ind: pd.DataFrame, geojson: dict, comp: str, instituicoes: pd.DataFrame) -> go.Figure:
    base = pd.DataFrame({"UF": list(REGIOES)}).merge(ind, on="UF", how="left")
    base["n"] = base["n"].fillna(0).astype(int)
    base["instituicoes"] = base["instituicoes"].fillna("sem dados com os filtros atuais")
    lim = float(base["media"].abs().max()) if base["media"].notna().any() else 1.0
    lim = lim or 1.0

    fig = px.choropleth(
        base, geojson=geojson, locations="UF", featureidkey="properties.abbrev_state",
        color="media", color_continuous_scale=ESCALA, range_color=(-lim, lim),
        custom_data=["n", "mediana", "desvio", "instituicoes"],
    )
    fig.update_traces(
        marker_line_color="white", marker_line_width=0.8,
        selected=dict(marker=dict(opacity=1)),
        unselected=dict(marker=dict(opacity=0.45)),
        hovertemplate=(
            "<b>%{location}</b><br>"
            f"Média de {comp}: " + "%{z:.3f}<br>"
            "Mediana: %{customdata[1]:.3f}<br>"
            "Desvio-padrão: %{customdata[2]:.3f}<br>"
            "Instituições: %{customdata[0]}<br><br>"
            "%{customdata[3]}<extra></extra>"
        ),
    )
    fundo = go.Choropleth(
        geojson=geojson, locations=list(REGIOES), z=[0] * len(REGIOES),
        featureidkey="properties.abbrev_state", showscale=False, hoverinfo="skip",
        colorscale=[[0, "#E2E8F0"], [1, "#E2E8F0"]],
        marker_line_color="white", marker_line_width=0.8,
    )
    fig.add_trace(fundo)
    fig.data = (fig.data[-1], *fig.data[:-1])  # coloca o fundo cinza por baixo
    fig.update_geos(fitbounds="locations", visible=False, bgcolor="rgba(0,0,0,0)")
    pontos = instituicoes.dropna(subset=["latitude", "longitude"]).copy()
    if not pontos.empty:
        # Quando duas ou mais IES compartilham as mesmas coordenadas municipais,
        # aplica-se um pequeno deslocamento apenas para visualização. As colunas
        # latitude/longitude originais permanecem intactas na base.
        pontos["lat_mapa"] = pontos["latitude"].astype(float)
        pontos["lon_mapa"] = pontos["longitude"].astype(float)
        grupos_coincidentes = pontos.groupby(["latitude", "longitude"], dropna=False)
        for _, grupo in grupos_coincidentes:
            if len(grupo) <= 1:
                continue
            n = len(grupo)
            for i, idx in enumerate(grupo.sort_values("IES_MUNICIPIO").index):
                angulo = 2 * np.pi * i / n
                deslocamento = 0.018  # aproximadamente 2 km
                latitude = float(pontos.at[idx, "latitude"])
                pontos.at[idx, "lat_mapa"] = latitude + deslocamento * np.sin(angulo)
                fator_lon = max(np.cos(np.radians(latitude)), 0.2)
                pontos.at[idx, "lon_mapa"] = float(pontos.at[idx, "longitude"]) + (deslocamento * np.cos(angulo) / fator_lon)

        pontos["ROTULO_MAPA"] = (
            pontos["NOME_IES"].astype(str) + " — "
            + pontos["municipio"].astype(str) + "/" + pontos["UF"].astype(str)
        )
        custom = pontos[["IES_MUNICIPIO", "PC1", "PC2"]].to_numpy()
        fig.add_trace(go.Scattergeo(
            lon=pontos["lon_mapa"], lat=pontos["lat_mapa"],
            text=pontos["ROTULO_MAPA"], customdata=custom,
            mode="markers",
            marker=dict(size=10, color="#F97316", line=dict(color="white", width=1.3), opacity=0.92),
            selected=dict(marker=dict(size=14, opacity=1, color="#C2410C")),
            unselected=dict(marker=dict(opacity=0.58)),
            name="Universidades",
            hovertemplate=(
                "<b>%{text}</b><br>"
                "PC1: %{customdata[1]:.3f}<br>"
                "PC2: %{customdata[2]:.3f}<br>"
                "Clique no marcador para abrir o perfil<extra></extra>"
            ),
        ))
    fig.update_layout(
        coloraxis_colorbar=dict(title=f"Média {comp}", thickness=12, len=0.6),
        clickmode="event+select", dragmode="select",
        geo=dict(scope="south america", projection_type="mercator"),
    )
    return estilizar(fig, 620).update_layout(margin=dict(l=0, r=0, t=0, b=0))


# =============================================================================
# 5. Páginas
# =============================================================================
def pagina_visao_geral(df: pd.DataFrame, ctx: Contexto) -> None:
    comp = ctx.comp
    cabecalho("Visão geral", f"Panorama nacional do componente {comp} com os filtros atuais.")
    d = df.dropna(subset=[comp])

    c = st.columns(5)
    with c[0]: kpi("Instituições", f"{len(d):,}".replace(",", "."))
    with c[1]: kpi("Estados", str(d["UF"].nunique()))
    with c[2]: kpi(f"Média de {comp}", fmt(d[comp].mean()))
    with c[3]: kpi(f"Mediana de {comp}", fmt(d[comp].median()))
    with c[4]: kpi(f"Desvio-padrão", fmt(d[comp].std()))

    esq, dir_ = st.columns(2, gap="large")
    with esq:
        st.subheader("Média por estado")
        ind = indicadores_uf(d, comp).sort_values("media")
        lim = ind["media"].abs().max() or 1
        fig = px.bar(
            ind, x="media", y="UF", orientation="h", color="media",
            color_continuous_scale=ESCALA, range_color=(-lim, lim),
            hover_data={"n": True, "mediana": ":.3f", "media": ":.3f"},
        )
        fig.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_title=f"Média de {comp}")
        mostrar(estilizar(fig, 640), "vg_media_uf")
    with dir_:
        st.subheader("Distribuição por categoria administrativa")
        fig = px.histogram(
            d, x=comp, color="CATEGORIA", nbins=40, barmode="overlay", opacity=0.65,
            marginal="box", color_discrete_sequence=PALETA,
        )
        fig.update_layout(xaxis_title=comp, yaxis_title="Instituições")
        mostrar(estilizar(fig, 640), "vg_hist")

    st.subheader("Maiores e menores escores")
    t1, t2 = st.columns(2, gap="large")
    for col, titulo, sub in (
        (t1, f"10 maiores em {comp}", d.nlargest(10, comp)),
        (t2, f"10 menores em {comp}", d.nsmallest(10, comp)),
    ):
        with col:
            st.caption(titulo)
            sub = sub.assign(ROTULO=sub["NOME_IES"].str[:40] + " (" + sub["UF"] + ")")
            fig = px.bar(sub.iloc[::-1], x=comp, y="ROTULO", orientation="h",
                         color=comp, color_continuous_scale=ESCALA,
                         range_color=(-d[comp].abs().max(), d[comp].abs().max()))
            fig.update_layout(coloraxis_showscale=False, yaxis_title=None)
            mostrar(estilizar(fig, 380), f"vg_rank_{titulo}")


def pagina_mapa(df: pd.DataFrame, ctx: Contexto) -> None:
    comp = ctx.comp
    cabecalho(
        "Mapa e instituições",
        "Clique em um estado para filtrar suas instituições ou em um marcador para abrir o perfil da universidade.",
    )

    ind = indicadores_uf(df, comp)
    instituicoes = df.dropna(subset=["latitude", "longitude"]).copy()
    ufs_disponiveis = sorted(df["UF"].dropna().unique().tolist())
    ids_validos = set(df["IES_MUNICIPIO"].astype(str))

    # Mantém as seleções coerentes com os filtros globais.
    st.session_state["ufs_foco"] = [
        uf for uf in st.session_state.get("ufs_foco", []) if uf in ufs_disponiveis
    ]
    if st.session_state.get("ies_foco", "") not in ids_validos:
        st.session_state["ies_foco"] = ""

    evento = st.plotly_chart(
        figura_mapa(ind, ctx.geojson, comp, instituicoes),
        key="mapa_universidades_estados",
        on_select="rerun",
        selection_mode="points",
        width="stretch",
        config=CFG_PLOT,
    )
    st.caption(
        "Cada marcador representa uma instituição. Quando várias instituições ficam no mesmo município, "
        "os pontos recebem um pequeno deslocamento visual para permitir a seleção individual. "
        "As coordenadas originais da cidade são preservadas na base."
    )

    estados_clicados = []
    ies_clicada = None
    try:
        pontos = evento["selection"]["points"]
    except (KeyError, TypeError):
        pontos = []

    for ponto in pontos:
        uf = ponto.get("location")
        if isinstance(uf, str) and uf in ufs_disponiveis:
            estados_clicados.append(uf)

        custom = ponto.get("customdata")
        # O Plotly pode devolver customdata como escalar ou como vetor.
        candidatos = [custom] if isinstance(custom, str) else (
            list(custom) if isinstance(custom, (list, tuple)) else []
        )
        for candidato in candidatos:
            if isinstance(candidato, str) and candidato in ids_validos:
                ies_clicada = candidato
                break

    if ies_clicada:
        st.session_state["ies_foco"] = ies_clicada
        uf_ies = df.loc[df["IES_MUNICIPIO"].astype(str) == ies_clicada, "UF"]
        if not uf_ies.empty:
            st.session_state["ufs_foco"] = [uf_ies.iloc[0]]
    elif estados_clicados:
        st.session_state["ufs_foco"] = list(dict.fromkeys(estados_clicados))
        st.session_state["ies_foco"] = ""

    estados = st.multiselect(
        "Estados em foco",
        ufs_disponiveis,
        key="ufs_foco",
        help="Clique nos estados do mapa ou selecione-os nesta lista. Use Shift para selecionar vários no mapa.",
    )

    sub = df[df["UF"].isin(estados)].copy() if estados else df.copy()
    sub = sub.dropna(subset=[comp])

    st.divider()
    rotulo = ", ".join(estados) if estados else "Brasil"
    c = st.columns(4)
    with c[0]:
        kpi("Instituições", f"{len(sub)}", rotulo)
    with c[1]:
        kpi("Estados", str(sub["UF"].nunique()))
    with c[2]:
        kpi(f"Média de {comp}", fmt(sub[comp].mean()))
    with c[3]:
        kpi(f"Mediana de {comp}", fmt(sub[comp].median()))

    # A seleção do marcador no mapa define automaticamente a instituição no seletor.
    opcoes_ies = sub.sort_values("NOME_IES")["IES_MUNICIPIO"].astype(str).tolist()
    if st.session_state.get("ies_foco", "") not in opcoes_ies:
        st.session_state["ies_foco"] = ""

    rotulos_ies = {
        str(row["IES_MUNICIPIO"]): f"{row['NOME_IES']} ({row['UF']})"
        for _, row in sub.iterrows()
    }
    escolhida = st.selectbox(
        "Instituição para detalhar",
        options=[""] + opcoes_ies,
        format_func=lambda valor: "Selecione uma instituição" if valor == "" else rotulos_ies.get(valor, valor),
        key="ies_foco",
    )

    aba_ies, aba_box, aba_perfil = st.tabs(["Instituições", "Boxplot", "Perfil da instituição"])

    with aba_ies:
        colunas = [c for c in ["NOME_IES", "municipio", "UF", "CATEGORIA", *ctx.pcs] if c in sub.columns]
        tabela = sub[colunas].sort_values(["UF", "NOME_IES"])
        st.caption(f"{len(tabela)} instituições no recorte: {rotulo}.")
        st.dataframe(tabela, hide_index=True, width="stretch", height=420,
                     column_config=config_colunas(tabela, ctx.pcs, comp))

    with aba_box:
        modo = st.radio(
            "Componente para comparar",
            ["Somente componente selecionado", "PC1 e PC2"],
            horizontal=True,
            key="modo_box_mapa",
        )
        if modo == "Somente componente selecionado":
            fig = px.box(sub, x="UF", y=comp, color="UF", points="all", hover_name="NOME_IES",
                         color_discrete_sequence=PALETA)
            fig.add_hline(y=0, line_dash="dot", line_color="#CBD5E1")
            fig.update_layout(showlegend=False, xaxis_title="Estado", yaxis_title=comp)
        else:
            longo = sub.melt(
                id_vars=["NOME_IES", "UF"], value_vars=[pc for pc in ["PC1", "PC2"] if pc in sub.columns],
                var_name="Componente", value_name="Escore",
            ).dropna()
            fig = px.box(longo, x="Componente", y="Escore", color="UF", points="all",
                         hover_name="NOME_IES", color_discrete_sequence=PALETA)
            fig.add_hline(y=0, line_dash="dot", line_color="#CBD5E1")
        mostrar(estilizar(fig, 440), "box_mapa_estados")

    with aba_perfil:
        if not escolhida:
            st.info("Clique em um marcador no mapa ou escolha uma instituição no seletor acima para abrir o perfil.")
        else:
            linha = sub.loc[sub["IES_MUNICIPIO"].astype(str) == escolhida].iloc[0]
            st.subheader(str(linha["NOME_IES"]))
            municipio = linha.get("municipio", "Município não identificado")
            st.caption(f"{municipio} / {linha['UF']} · {linha['CATEGORIA']}")
            a, b = st.columns(2)
            with a:
                kpi("PC1", fmt(linha.get("PC1", np.nan)))
            with b:
                kpi("PC2", fmt(linha.get("PC2", np.nan)))

            # Mostra as variáveis adicionais do arquivo Excel, sem repetir identificadores técnicos.
            ocultar = {
                "PC3", "PC4", "PC5", "latitude", "longitude", "codigo_ibge",
                "CO_MUNICIPIO", "IES_MUNICIPIO", "NOME_IES", "UF", "REGIAO",
                "CATEGORIA", "PC1", "PC2", "CO_IES", "CO_UF",
            }
            campos = [
                coluna for coluna in linha.index
                if coluna not in ocultar and not coluna.endswith("_DADO")
                and pd.notna(linha[coluna])
            ]
            perfil = pd.DataFrame({"Variável": campos, "Valor": [linha[c] for c in campos]})
            st.dataframe(perfil, hide_index=True, width="stretch")


def pagina_distribuicoes(df: pd.DataFrame, ctx: Contexto) -> None:
    comp, pcs = ctx.comp, ctx.pcs
    cabecalho("Distribuições", f"Como o {comp} se distribui entre estados, regiões e categorias.")
    d = df.dropna(subset=[comp])
    aba1, aba2, aba3 = st.tabs(["Boxplot por estado", "Comparar grupos", "Mapa de calor"])

    with aba1:
        c1, c2 = st.columns(2)
        cor = c1.radio("Colorir por", ["Nenhum", "CATEGORIA", "REGIAO"], horizontal=True,
                       format_func=lambda x: {"Nenhum": "Nenhum", "CATEGORIA": "Categoria", "REGIAO": "Região"}[x])
        pts = c2.radio("Pontos", ["outliers", "all"], horizontal=True,
                       format_func=lambda x: "Apenas atípicos" if x == "outliers" else "Todas as instituições")
        ordem = d.groupby("UF")[comp].median().sort_values(ascending=False).index.tolist()
        fig = px.box(d, x="UF", y=comp, color=None if cor == "Nenhum" else cor,
                     category_orders={"UF": ordem}, points=pts, hover_name="NOME_IES",
                     color_discrete_sequence=PALETA)
        fig.add_hline(y=0, line_dash="dot", line_color="#CBD5E1")
        mostrar(estilizar(fig, 520), "dist_box_uf")
        st.caption("Estados ordenados pela mediana, do maior para o menor.")

    with aba2:
        c1, c2 = st.columns(2)
        grupo = c1.selectbox("Agrupar por", ["CATEGORIA", "REGIAO"],
                             format_func=lambda x: "Categoria administrativa" if x == "CATEGORIA" else "Região")
        tipo = c2.radio("Gráfico", ["Boxplot", "Violino"], horizontal=True)
        if tipo == "Boxplot":
            fig = px.box(d, x=grupo, y=comp, color=grupo, points="outliers",
                         hover_name="NOME_IES", color_discrete_sequence=PALETA)
        else:
            fig = px.violin(d, x=grupo, y=comp, color=grupo, box=True, points=False,
                            color_discrete_sequence=PALETA)
        fig.update_layout(showlegend=False, xaxis_title=None)
        mostrar(estilizar(fig, 480), "dist_grupos")

    with aba3:
        piv = df.groupby("UF")[pcs].mean().sort_index()
        lim = float(np.nanmax(np.abs(piv.values))) or 1
        fig = px.imshow(piv, color_continuous_scale=ESCALA, zmin=-lim, zmax=lim,
                        aspect="auto", text_auto=".2f")
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        mostrar(estilizar(fig, 760), "dist_heat")


def destacar_instituicao(fig: go.Figure, d: pd.DataFrame, x: str, y: str,
                         escolhidas: list[str], agrupar: str | None = None) -> int:
    """Sobrepõe um marcador grande nas instituições escolhidas na busca."""
    if not escolhidas:
        return 0
    achadas = d[d["NOME_IES"].isin(escolhidas)]
    if achadas.empty:
        return 0
    base_tracos = list(fig.data)
    blocos = achadas.groupby(agrupar) if agrupar else [(None, achadas)]
    for chave, g in blocos:
        # Reaproveita o grupo de posição do boxplot correspondente, para o destaque cair sobre ele.
        ref = next((t for t in base_tracos if agrupar is None or t.name == str(chave)), None)
        fig.add_trace(go.Box(
            x=g[x], y=g[y], text=g["NOME_IES"] + " (" + g["UF"] + ")",
            boxpoints="all", jitter=0, pointpos=-1.8,
            fillcolor="rgba(0,0,0,0)", line=dict(color="rgba(0,0,0,0)"),
            marker=dict(size=15, color="#FACC15", line=dict(color="#1B2A41", width=2)),
            offsetgroup=ref.offsetgroup if ref else None,
            alignmentgroup=ref.alignmentgroup if ref else None,
            showlegend=False, name="Destaque",
            hovertemplate="<b>%{text}</b><br>%{y:.2f}<extra></extra>",
        ))
    return len(achadas)


def pagina_boxplots(df: pd.DataFrame, ctx: Contexto) -> None:
    cabecalho("Boxplots das variáveis",
              "Distribuição de " + ", ".join(VARIAVEIS_BOX) + " entre as instituições, com os filtros atuais.")
    try:
        box = carregar_boxplot()
    except FileNotFoundError:
        st.error(f"Arquivo '{ARQUIVO_BOXPLOT}' não encontrado. Coloque-o na mesma pasta do app.py.")
        return

    variaveis = [v for v in VARIAVEIS_BOX if v in box.columns]
    # O cruzamento com a base filtrada faz os filtros globais valerem também aqui.
    chaves = df[["IES_MUNICIPIO", "NOME_IES", "UF", "REGIAO", "CATEGORIA"]].copy()
    chaves["IES_MUNICIPIO"] = chaves["IES_MUNICIPIO"].astype(str).str.strip()
    base = chaves.merge(box[["IES_MUNICIPIO", *variaveis]], on="IES_MUNICIPIO", how="inner")
    if base.empty:
        st.warning("Nenhuma instituição com dados dessas variáveis nos filtros atuais.")
        return

    c = st.columns(3)
    with c[0]: kpi("Instituições", f"{len(base):,}".replace(",", "."))
    with c[1]: kpi("Estados", str(base["UF"].nunique()))
    with c[2]: kpi("Variáveis", str(len(variaveis)), ", ".join(variaveis))

    opcoes_busca = sorted(base["NOME_IES"].dropna().unique().tolist())
    # Mantém a seleção coerente com os filtros globais.
    st.session_state["bx_busca"] = [n for n in st.session_state.get("bx_busca", []) if n in opcoes_busca]
    busca = st.multiselect(
        "Buscar instituição", opcoes_busca, key="bx_busca",
        placeholder="Comece a digitar o nome e escolha na lista",
        help="As sugestões aparecem conforme você digita. As escolhidas são destacadas nos boxplots.",
    )
    if busca:
        n_reg = int(base["NOME_IES"].isin(busca).sum())
        st.caption(f"{len(busca)} instituição(ões) destacada(s) em amarelo ({n_reg} registro(s)).")

    aba1, aba2, aba3 = st.tabs(["Todas as variáveis", "Variável por grupo", "Resumo estatístico"])

    with aba1:
        cor = st.radio("Colorir por", ["Nenhum", "CATEGORIA", "REGIAO"], horizontal=True,
                       format_func=lambda x: {"Nenhum": "Nenhum", "CATEGORIA": "Categoria", "REGIAO": "Região"}[x],
                       key="bx_cor")
        longo = base.melt(
            id_vars=["NOME_IES", "UF", "REGIAO", "CATEGORIA"], value_vars=variaveis,
            var_name="Variável", value_name="Valor",
        ).dropna(subset=["Valor"])
        fig = px.box(longo, x="Variável", y="Valor", color=None if cor == "Nenhum" else cor,
                     category_orders={"Variável": variaveis}, points="all", hover_name="NOME_IES",
                     hover_data={"UF": True, "CATEGORIA": True, "Variável": False},
                     color_discrete_sequence=PALETA)
        fig.update_traces(jitter=0.4, pointpos=-1.8, marker=dict(size=6, opacity=0.75))
        destacar_instituicao(fig, longo, "Variável", "Valor", busca, None if cor == "Nenhum" else cor)
        fig.update_layout(xaxis_title=None)
        mostrar(estilizar(fig, 520), "bx_todas")
        st.caption("Cada ponto é uma instituição: passe o cursor para ver qual é.")

    with aba2:
        c1, c2 = st.columns(2)
        var = c1.selectbox("Variável", variaveis, key="bx_var")
        grupo = c2.selectbox("Agrupar por", ["UF", "CATEGORIA", "REGIAO"],
                             format_func=lambda x: {"UF": "Estado", "CATEGORIA": "Categoria administrativa",
                                                    "REGIAO": "Região"}[x],
                             key="bx_grupo")
        d = base.dropna(subset=[var])
        ordem = d.groupby(grupo)[var].median().sort_values(ascending=False).index.tolist()
        fig = px.box(d, x=grupo, y=var, color=grupo, category_orders={grupo: ordem},
                     points="all", hover_name="NOME_IES",
                     hover_data={"UF": True, "CATEGORIA": True, grupo: False},
                     color_discrete_sequence=PALETA)
        fig.update_traces(jitter=0.4, pointpos=-1.8, marker=dict(size=6, opacity=0.75))
        destacar_instituicao(fig, d, grupo, var, busca, grupo)
        fig.update_layout(showlegend=False, xaxis_title=None)
        mostrar(estilizar(fig, 480), "bx_grupo_fig")
        st.caption("Cada ponto é uma instituição; grupos ordenados pela mediana, do maior para o menor.")

    with aba3:
        resumo = base[variaveis].describe().T.rename(columns={
            "count": "n", "mean": "Média", "std": "Desvio-padrão", "min": "Mínimo",
            "25%": "Q1", "50%": "Mediana", "75%": "Q3", "max": "Máximo",
        })
        resumo.index.name = "Variável"
        resumo = resumo.reset_index()
        st.dataframe(resumo, hide_index=True, width="stretch",
                     column_config={col: st.column_config.NumberColumn(col, format="%.2f")
                                    for col in resumo.columns if col not in ("Variável", "n")})
        saida = base[["NOME_IES", "UF", "CATEGORIA", *variaveis]]
        st.download_button("Baixar variáveis (CSV)", saida.to_csv(index=False).encode("utf-8-sig"),
                           "ies_boxplot.csv", "text/csv")


# ----------------------------- Agrupamentos ----------------------------------
from analise_multivariada import X, escores
X= X.apply(pd.to_numeric, errors="coerce")
X1= X[['TAP', 'TCA', 'TDA', 'TCAN', 'TADA']]
PCs= escores[['PC1', 'PC2']]
df_agrupado= df_agrupamento = pd.concat([X1, PCs], axis=1)


@st.cache_data(show_spinner="Agrupando…")
def agrupar(
    X: pd.DataFrame,
    metodo: str,
    k: int,
    padronizar: bool
):

    Z = (
        StandardScaler().fit_transform(X)
        if padronizar
        else X.to_numpy(dtype=float)
    )

    if metodo == "K-Means":

        modelo = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        )

        rot = modelo.fit_predict(Z)
        arvore = None
        coph = np.nan

    else:

        metodos = {
            "Single": "single",
            "Complete": "complete",
            "Average": "average",
            "Ward": "ward"
        }

        D = pdist(Z, metric="euclidean")

        arvore = linkage(
            Z,
            method=metodos[metodo],
            metric= 'euclidean'
        )

        rot = cut_tree(
            arvore,
            n_clusters=k
        ).flatten()

        coph, _ = cophenet(arvore, D)

    sil = silhouette_score(
        Z,
        rot,
        sample_size=min(len(Z), 3000),
        random_state=0
    )

    return rot, float(sil), arvore, float(coph)



@st.cache_data(show_spinner="Calculando diagnóstico…")
def diagnostico_k(
    X: pd.DataFrame,
    padronizar: bool,
    kmax: int = 10
) -> pd.DataFrame:

    Z = (
        StandardScaler().fit_transform(X)
        if padronizar
        else X.to_numpy(dtype=float)
    )

    metodos = [
        "K-Means",
        "Single",
        "Complete",
        "Average",
        "Ward"
    ]

    D = pdist(Z, metric="euclidean")

    arvores = {
        metodo: linkage(D, method=metodo.lower())
        for metodo in ["Single", "Complete", "Average", "Ward"]
    }

    linhas = []

    limite = min(kmax, len(Z) - 1)

    for metodo in metodos:

        for k in range(2, limite + 1):

            if metodo == "K-Means":

                modelo = KMeans(
                    n_clusters=k,
                    n_init=10,
                    random_state=42
                )

                rot = modelo.fit_predict(Z)
                inercia = modelo.inertia_

            else:

                rot = cut_tree(
                    arvores[metodo],
                    n_clusters=k
                ).flatten()

                inercia = np.nan

            sil = silhouette_score(
                Z,
                rot,
                sample_size=min(len(Z), 3000),
                random_state=0
            )

            linhas.append({
                "Método": metodo,
                "k": k,
                "Inércia": inercia,
                "Silhueta": sil
            })

    return pd.DataFrame(linhas)





def plotar_dendrograma(arvore, metodo, altura=600):

    fig, ax = plt.subplots(figsize=(14, 7))

    dendrogram(
        arvore,
        truncate_mode="lastp",
        p=60,
        show_leaf_counts=True,
        no_labels=True,
        ax=ax
    )

    ax.set_title(f"Dendrograma — {metodo}")
    ax.set_xlabel("Instituições / agrupamentos")
    ax.set_ylabel("Distância de agrupamento")

    fig.tight_layout()

    return fig










def plotar_heatmap(base, feats, tipo):

    dados = base[feats].astype(float).copy()

    if tipo == "Padronizado":

        matriz = StandardScaler().fit_transform(dados)

        titulo = "Heatmap — valores padronizados (Z-score)"
        legenda = "Z-score"
        escala = "Magma"

    else:

        matriz = dados.to_numpy()

        titulo = "Heatmap — valores originais"
        legenda = "Valor observado"
        escala = "Magma"

    heat = pd.DataFrame(
        matriz,
        columns=feats,
        index=base.index
    )

    # Ordenação por grupo
    ordem = base.sort_values(
        ["GRUPO", feats[0]]
    ).index

    heat = heat.loc[ordem]

    nomes = base.loc[ordem, "NOME_IES"].astype(str).tolist()
    grupos = base.loc[ordem, "GRUPO"].tolist()

    # Informações para o hover de cada célula
    customdata = np.empty(
        (len(nomes), len(feats), 2),
        dtype=object
    )

    customdata[:, :, 0] = np.repeat(
        np.array(nomes)[:, None],
        len(feats),
        axis=1
    )

    customdata[:, :, 1] = np.repeat(
        np.array(grupos)[:, None],
        len(feats),
        axis=1
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=heat.values,
            x=feats,
            y=nomes,
            colorscale=escala,
            colorbar=dict(title=legenda),
            customdata=customdata,
            hovertemplate=(
                "Instituição: %{customdata[0]}<br>"
                "Variável: %{x}<br>"
                + legenda + ": %{z:.4f}<br>"
                "Grupo: %{customdata[1]}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=titulo,
        xaxis_title="Variáveis",
        yaxis_title="Instituições",
        height=max(500, min(len(base) * 8, 1200))
    )

    fig.update_yaxes(
        showticklabels=False,
        autorange="reversed"
    )

    return fig








def pagina_agrupamentos(df_agrupado, ctx: Contexto) -> None:

    pcs = [v for v in ctx.pcs if v in df_agrupado.columns]

    variaveis_originais = [
        "TAP",
        "TCA",
        "TDA",
        "TCAN",
        "TADA"
    ]

    variaveis_originais = [
        v for v in variaveis_originais if v in df_agrupado.columns
    ]

    cabecalho(
        "Análise de agrupamentos",
        "Agrupe instituições com perfis parecidos a partir dos componentes principais ou das variáveis originais."
    )

    # --------------------------------------------------
    # 1. SELEÇÃO DA BASE
    # --------------------------------------------------

    fonte = st.radio(
        "Base utilizada no agrupamento",
        ["Componentes principais", "Variáveis originais"],
        horizontal=True
    )

    if fonte == "Componentes principais":

        disponiveis = pcs
        padrao_padronizar = False

    else:

        disponiveis = variaveis_originais
        padrao_padronizar = True

    if len(disponiveis) < 2:

        st.warning(
            "Não foram encontradas pelo menos duas variáveis disponíveis para esta seleção."
        )
        return

    # --------------------------------------------------
    # 2. CONTROLES
    # --------------------------------------------------

    c = st.columns([1.2, 1, 1.7, 1])

    metodo = c[0].selectbox(
        "Método",
        ["K-Means", "Single", "Complete", "Average", "Ward"]
    )

    k = c[1].slider(
        "Número de grupos",
        2, 10, 4
    )

    feats = c[2].multiselect(
        "Variáveis",
        disponiveis,
        default=disponiveis
    )

    padronizar = c[3].toggle(
        "Padronizar",
        value=padrao_padronizar,
        help="Padroniza as variáveis antes do agrupamento."
    )

    if len(feats) < 2:

        st.warning("Selecione pelo menos duas variáveis.")
        return

    # --------------------------------------------------
    # 3. PREPARAÇÃO DOS DADOS
    # --------------------------------------------------

    base = df_agrupado.copy()

    # Converte as variáveis selecionadas para formato numérico
    for v in feats:

        base[v] = pd.to_numeric(
            base[v],
            errors="coerce"
        )

    base = base.dropna(subset=feats).copy()

    # Remove valores infinitos
    base = base[
        np.isfinite(base[feats]).all(axis=1)
    ].copy()

    if len(base) <= k + 1:

        st.warning(
            "Há poucas instituições para esse número de grupos. Reduza k ou afrouxe os filtros."
        )
        return

    if any(base[v].nunique() < 2 for v in feats):

        st.warning(
            "Uma ou mais variáveis selecionadas possuem valores constantes. Retire-as do agrupamento."
        )
        return

    # --------------------------------------------------
    # 4. AGRUPAMENTO
    # --------------------------------------------------

    rot, sil, arvore, coph = agrupar(
        base[feats],
        metodo,
        k,
        padronizar
    )

    # Ordena os grupos por tamanho
    ordem = pd.Series(rot).value_counts().index.tolist()

    nomes = {
        antigo: f"Grupo {i + 1}"
        for i, antigo in enumerate(ordem)
    }

    base["GRUPO"] = pd.Series(
        rot,
        index=base.index
    ).map(nomes)

    grupos = [
        f"Grupo {i + 1}"
        for i in range(len(ordem))
    ]

    cores = {
        g: PALETA[i % len(PALETA)]
        for i, g in enumerate(grupos)
    }

    orden = {"GRUPO": grupos}

    # --------------------------------------------------
    # 5. INDICADORES
    # --------------------------------------------------

    m = st.columns(4)

    with m[0]:

        kpi(
            "Instituições agrupadas",
            str(len(base))
        )

    with m[1]:

        kpi(
            "Silhueta média",
            fmt(sil, 2),
            "Próximo de 1 = maior separação"
        )

    with m[2]:

        maior = base["GRUPO"].value_counts()

        kpi(
            "Maior grupo",
            str(maior.iloc[0]),
            maior.index[0]
        )

    with m[3]:

        if metodo == "K-Means":

            kpi(
                "Correlação cofenética",
                "N/A",
                "Não se aplica ao K-Means"
            )

        else:

            kpi(
                "Correlação cofenética",
                fmt(coph, 3),
                "Fidelidade da estrutura hierárquica"
            )

    # --------------------------------------------------
    # 6. ABAS
    # --------------------------------------------------

    aba1, aba2, aba3, aba4, aba5, aba6 = st.tabs([
        "Quantos grupos?",
        "Dispersão",
        "Perfil dos grupos",
        "Composição",
        "Dendrograma",
        "Heatmap"
    ])

    # ==================================================
    # ABA 1 - DIAGNÓSTICO
    # ==================================================

    with aba1:

        diag = diagnostico_k(
            base[feats],
            padronizar
        )

        e, d_ = st.columns(2)

        with e:

            diag_km = diag[
                diag["Método"] == "K-Means"
            ]

            fig = px.line(
                diag_km,
                x="k",
                y="Inércia",
                markers=True,
                title="Cotovelo — K-Means"
            )

            fig.update_traces(
                line_color=PALETA[0]
            )

            mostrar(
                estilizar(fig, 360),
                "ag_cotovelo"
            )

        with d_:

            fig = px.line(
                diag,
                x="k",
                y="Silhueta",
                color="Método",
                markers=True,
                title="Silhueta por método"
            )

            mostrar(
                estilizar(fig, 360),
                "ag_silhueta"
            )

        st.caption(
            "A inércia é exclusiva do K-Means. A silhueta permite comparar os cinco métodos."
        )

        tabela_diag = diag.pivot(
            index="k",
            columns="Método",
            values="Silhueta"
        ).round(4)

        st.dataframe(
            tabela_diag,
            width="stretch"
        )

    # ==================================================
    # ABA 2 - DISPERSÃO
    # ==================================================

    with aba2:

        a, b = st.columns(2)

        x = a.selectbox(
            "Eixo X",
            feats,
            index=0
        )

        y = b.selectbox(
            "Eixo Y",
            feats,
            index=1
        )

        fig = px.scatter(
            base,
            x=x,
            y=y,
            color="GRUPO",
            color_discrete_map=cores,
            category_orders=orden,
            hover_name="NOME_IES",
            hover_data={
                "UF": True,
                "CATEGORIA": True,
                "GRUPO": False
            },
            opacity=0.8,
            title=f"Dispersão — {x} × {y}"
        )

        cent = (
            base.groupby("GRUPO")[[x, y]]
            .mean()
            .reindex(grupos)
            .reset_index()
        )

        fig.add_trace(
            go.Scatter(
                x=cent[x],
                y=cent[y],
                mode="markers+text",
                text=cent["GRUPO"],
                textposition="top center",
                marker=dict(
                    symbol="diamond",
                    size=14,
                    color="#1B2A41",
                    line=dict(
                        color="white",
                        width=1.5
                    )
                ),
                showlegend=False,
                hoverinfo="skip"
            )
        )

        if fonte == "Componentes principais":

            fig.add_hline(
                y=0,
                line_dash="dot",
                line_color="#CBD5E1"
            )

            fig.add_vline(
                x=0,
                line_dash="dot",
                line_color="#CBD5E1"
            )

        mostrar(
            estilizar(fig, 560),
            "ag_scatter"
        )

    # ==================================================
    # ABA 3 - PERFIL DOS GRUPOS
    # ==================================================

    with aba3:

        e, d_ = st.columns([1, 1.2], gap="large")

        with e:

            st.caption(
                "Valor médio de cada variável por grupo"
            )

            perfil = (
                base.groupby("GRUPO")[feats]
                .mean()
                .reindex(grupos)
            )

            if fonte == "Componentes principais":

                lim = float(
                    np.abs(perfil.values).max()
                ) or 1

                fig = px.imshow(
                    perfil,
                    color_continuous_scale=ESCALA,
                    zmin=-lim,
                    zmax=lim,
                    text_auto=".2f",
                    aspect="auto"
                )

            else:

                fig = px.imshow(
                    perfil,
                    color_continuous_scale=ESCALA,
                    text_auto=".2f",
                    aspect="auto"
                )

            fig.update_layout(
                xaxis_title=None,
                yaxis_title=None,
                title="Médias por grupo"
            )

            mostrar(
                estilizar(fig, 400),
                "ag_perfil"
            )

        with d_:

            var = st.selectbox(
                "Boxplot da variável",
                feats,
                index=feats.index(ctx.comp)
                if ctx.comp in feats else 0
            )

            fig = px.box(
                base,
                x="GRUPO",
                y=var,
                color="GRUPO",
                color_discrete_map=cores,
                category_orders=orden,
                points="outliers",
                hover_name="NOME_IES",
                title=f"Distribuição de {var} por grupo"
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title=None
            )

            mostrar(
                estilizar(fig, 360),
                "ag_box"
            )

    # ==================================================
    # ABA 4 - COMPOSIÇÃO
    # ==================================================

    with aba4:

        e, d_ = st.columns(2, gap="large")

        with e:

            st.caption(
                "Participação de cada grupo em cada estado (%)"
            )

            ct = (
                pd.crosstab(
                    base["UF"],
                    base["GRUPO"],
                    normalize="index"
                )[grupos] * 100
            )

            fig = px.imshow(
                ct,
                color_continuous_scale="Teal",
                aspect="auto",
                text_auto=".0f"
            )

            fig.update_layout(
                xaxis_title=None,
                yaxis_title=None,
                coloraxis_showscale=False
            )

            mostrar(
                estilizar(fig, 700),
                "ag_uf"
            )

        with d_:

            st.caption(
                "Grupos por categoria administrativa"
            )

            ct = (
                base.groupby(
                    ["CATEGORIA", "GRUPO"]
                )
                .size()
                .reset_index(name="IES")
            )

            fig = px.bar(
                ct,
                y="CATEGORIA",
                x="IES",
                color="GRUPO",
                orientation="h",
                color_discrete_map=cores,
                category_orders=orden,
                barmode="stack"
            )

            fig.update_layout(
                yaxis_title=None
            )

            mostrar(
                estilizar(fig, 340),
                "ag_cat"
            )

        # Exportação
        saida = base[
            [
                "NOME_IES",
                "UF",
                "CATEGORIA",
                *feats,
                "GRUPO"
            ]
        ]

        st.download_button(
            "Baixar instituições com grupo (CSV)",
            saida.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "ies_agrupamentos.csv",
            "text/csv"
        )

    # ==================================================
    # ABA 5 - DENDROGRAMA
    # ==================================================

    with aba5:

        if metodo == "K-Means":

            st.info(
                "O K-Means não produz dendrograma nem possui correlação cofenética."
            )

        else:

            e, d_ = st.columns(2)

            with e:

                kpi(
                    "Correlação cofenética",
                    fmt(coph, 4)
                )

            with d_:

                kpi(
                    "Método hierárquico",
                    metodo
                )

            st.caption(
                "A correlação cofenética compara as distâncias originais com as distâncias representadas pela árvore hierárquica."
            )

            fig = plotar_dendrograma(
                arvore,
                metodo
            )

            st.pyplot(
                fig,
                width="stretch"
            )

            plt.close(fig)

    # ==================================================
    # ABA 6 - HEATMAP
    # ==================================================

    with aba6:

        tipo_heatmap = st.radio(
        "Tipo de valores:",
        ["Padronizado", "Valores originais"],
        horizontal=True,
        key="tipo_heatmap"
        )

        st.caption(
            "Cada linha representa uma instituição e cada coluna representa uma variável. As instituições estão organizadas por grupo."
        )

        fig = plotar_heatmap(base, feats, tipo_heatmap)

        mostrar(
            estilizar(fig, fig.layout.height),
            "ag_heatmap"
        )

        st.caption(
            "Os valores foram padronizados exclusivamente para visualização. Vermelho representa valores relativamente maiores e azul valores relativamente menores."
        )



def pagina_dados(df: pd.DataFrame, ctx: Contexto) -> None:
    cabecalho("Dados", "Tabela completa com os filtros globais aplicados.")
    busca = st.text_input("Buscar instituição", placeholder="Digite parte do nome")
    d = df[df["NOME_IES"].str.contains(busca, case=False, na=False, regex=False)] if busca else df
    excluir = {"PC3", "PC4", "PC5", "latitude", "longitude", "codigo_ibge"}
    colunas = [c for c in d.columns if c not in excluir and not c.endswith("_DADO")]
    tabela = d[colunas].sort_values(ctx.comp, ascending=False)
    st.caption(f"{len(tabela)} instituições · variáveis originais incorporadas à tabela")
    st.dataframe(tabela, hide_index=True, width="stretch", height=560,
                 column_config=config_colunas(tabela, ctx.pcs, ctx.comp))
    st.download_button("Baixar tabela (CSV)", tabela.to_csv(index=False).encode("utf-8-sig"),
                       "ies_filtrado.csv", "text/csv")


# =============================================================================
# 6. Registro de páginas  ->  para criar uma análise nova, adicione uma linha
# =============================================================================
PAGINAS = {
    "Visão geral": pagina_visao_geral,
    "Mapa e instituições": pagina_mapa,
    "Distribuições": pagina_distribuicoes,
    "Boxplots": pagina_boxplots,
    "Agrupamentos": pagina_agrupamentos,
    "Dados": pagina_dados,
}


# =============================================================================
# 7. Aplicação
# =============================================================================
def main() -> None:
    try:
        df_all, pcs = carregar_dados(ARQUIVO_DADOS)
    except FileNotFoundError:
        st.error(f"Arquivo '{ARQUIVO_DADOS}' não encontrado. Coloque-o na mesma pasta do app.py.")
        st.stop()
    try:
        geojson = carregar_geojson()
    except Exception as erro:
        st.error(f"Não foi possível carregar '{ARQUIVO_GEOJSON}' (deve ficar ao lado do app.py): {erro}")
        st.stop()

    with st.sidebar:
        st.markdown('<div class="marca">Desempenho das IES<small>Componentes principais por estado</small></div>',
                    unsafe_allow_html=True)
        st.write("")
        pagina = st.radio("Navegação", list(PAGINAS), label_visibility="collapsed")
        st.divider()
        st.markdown("**Filtros globais**")
        comp = st.selectbox("Componente principal", ["PC1", "PC2"])
        regioes = st.multiselect("Região", sorted(df_all["REGIAO"].unique()),
                                 default=sorted(df_all["REGIAO"].unique()))
        cats = st.multiselect("Categoria administrativa", sorted(df_all["CATEGORIA"].unique()),
                              default=sorted(df_all["CATEGORIA"].unique()))
        minimo = st.slider("Mínimo de IES por estado", 1, 20, 1)

    df = df_all[df_all["REGIAO"].isin(regioes) & df_all["CATEGORIA"].isin(cats)]
    df = df[df.groupby("UF")["UF"].transform("size") >= minimo]
    if df.empty:
        st.warning("Nenhuma instituição com esses filtros. Ajuste a barra lateral.")
        st.stop()

    PAGINAS[pagina](df, Contexto(comp=comp, pcs=pcs, geojson=geojson))


main()
