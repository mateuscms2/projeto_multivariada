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

# =============================================================================
# 1. Configuração geral
# =============================================================================
st.set_page_config(page_title="Desempenho das IES", page_icon="🎓", layout="wide")

ARQUIVO_DADOS = "escores_mapa.csv"
ARQUIVO_GEOJSON = "estados_brasil.geojson"  # geometria embutida (não precisa de geobr)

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
    df = pd.read_csv(caminho, encoding="utf-8-sig")
    df["UF"] = df["UF"].astype(str).str.strip().str.upper()
    df = df.dropna(subset=["UF", "PC1"]).copy()

    df["NOME_IES"] = (
        df["IES_MUNICIPIO"].astype(str)
        .str.replace(r"-\d{7}-T\d+$", "", regex=True).str.strip()
    )
    df["CATEGORIA"] = df["TP_CATEGORIA_ADMINISTRATIVA"].map(
        lambda v: CATEGORIAS.get(v, str(v))
    )
    df["REGIAO"] = df["UF"].map(REGIOES).fillna("Outras")

    pcs = sorted(
        [c for c in df.columns if re.fullmatch(r"PC\d+", c)],
        key=lambda c: int(c[2:]),
    )
    return df, pcs


@st.cache_data(show_spinner="Carregando mapa…")
def carregar_geojson() -> dict:
    caminho = Path(__file__).parent / ARQUIVO_GEOJSON
    return json.loads(caminho.read_text(encoding="utf-8"))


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
def figura_mapa(ind: pd.DataFrame, geojson: dict, comp: str) -> go.Figure:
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
    fig.update_layout(
        coloraxis_colorbar=dict(title=f"Média {comp}", thickness=12, len=0.6),
        dragmode=False,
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
    comp, pcs = ctx.comp, ctx.pcs
    cabecalho("Mapa e instituições",
              "Clique em um estado (Shift para vários) ou escolha na lista para ver as instituições.")
    ind = indicadores_uf(df, comp)
    opcoes = sorted(ind["UF"])

    # mantém a seleção manual coerente quando os filtros mudam
    st.session_state["ufs_foco"] = [u for u in st.session_state.get("ufs_foco", []) if u in opcoes]

    col_mapa, col_det = st.columns([1.1, 1], gap="large")
    with col_mapa:
        evento = st.plotly_chart(
            figura_mapa(ind, ctx.geojson, comp), key="mapa_brasil", on_select="rerun",
            selection_mode="points", width="stretch", config=CFG_PLOT,
        )
        try:
            pontos = evento["selection"]["points"]
        except (KeyError, TypeError):
            pontos = []
        clicados = [p.get("location") for p in pontos if p.get("location") in opcoes]
        manual = st.multiselect("Estados em foco", opcoes, key="ufs_foco",
                                help="Use a lista se preferir não clicar no mapa. O clique no mapa tem prioridade.")
    sel = list(dict.fromkeys(clicados)) or manual

    with col_det:
        if not sel:
            st.info("Nenhum estado selecionado. Os números abaixo mostram o Brasil.")
            sub = df.dropna(subset=[comp])
            rotulo = "Brasil"
        else:
            sub = df[df["UF"].isin(sel)].dropna(subset=[comp])
            rotulo = ", ".join(sel)
        k = st.columns(3)
        with k[0]: kpi("Instituições", str(len(sub)), rotulo[:28])
        with k[1]: kpi(f"Média de {comp}", fmt(sub[comp].mean()))
        with k[2]: kpi(f"Mediana de {comp}", fmt(sub[comp].median()))
        if not sel:
            return

        aba_ies, aba_box, aba_perfil = st.tabs(["Instituições", "Boxplot", "Perfil da instituição"])

        with aba_ies:
            tabela = sub.sort_values(comp, ascending=False)[["NOME_IES", "UF", "CATEGORIA", *pcs]]
            st.dataframe(tabela, hide_index=True, width="stretch", height=480,
                         column_config=config_colunas(tabela, pcs, comp))

        with aba_box:
            modo = st.radio("Mostrar", [f"Somente {comp}", "Todos os componentes"],
                            horizontal=True, key="modo_box")
            if modo.startswith("Somente"):
                fig = go.Figure()
                fig.add_trace(go.Box(y=df[comp].dropna(), name="Brasil", boxpoints=False,
                                     marker_color=COR_NEUTRA))
                for i, uf in enumerate(sel):
                    s = sub[sub["UF"] == uf]
                    fig.add_trace(go.Box(
                        y=s[comp], name=uf, boxpoints="all", jitter=0.5, pointpos=0,
                        text=s["NOME_IES"], marker_color=PALETA[i % len(PALETA)],
                        hovertemplate="%{text}<br>" + comp + ": %{y:.3f}<extra>" + uf + "</extra>",
                    ))
                fig.add_hline(y=0, line_dash="dot", line_color="#CBD5E1")
                fig.update_layout(yaxis_title=comp, showlegend=False)
            else:
                longo = sub.melt(id_vars=["NOME_IES", "UF"], value_vars=pcs,
                                 var_name="Componente", value_name="Valor").dropna()
                fig = px.box(longo, x="Componente", y="Valor", color="UF", points="all",
                             hover_name="NOME_IES", color_discrete_sequence=PALETA)
                fig.add_hline(y=0, line_dash="dot", line_color="#CBD5E1")
            mostrar(estilizar(fig, 480), "box_mapa")

        with aba_perfil:
            ies = sub.sort_values("NOME_IES")
            idx = st.selectbox(
                "Instituição", ies.index,
                format_func=lambda i: f"{ies.at[i, 'NOME_IES']} ({ies.at[i, 'UF']})",
            )
            linha = df.loc[idx]
            ufs_linha = df[df["UF"] == linha["UF"]]
            fig = go.Figure()
            for nome, serie, cor, preenche in (
                ("Brasil", df[pcs].mean(), COR_NEUTRA, None),
                (f"Média de {linha['UF']}", ufs_linha[pcs].mean(), PALETA[1], None),
                ("Instituição", linha[pcs].astype(float), PALETA[0], "toself"),
            ):
                fig.add_trace(go.Scatterpolar(
                    r=[*serie.values, serie.values[0]], theta=[*pcs, pcs[0]],
                    name=nome, line=dict(color=cor), fill=preenche, opacity=0.9,
                ))
            mostrar(estilizar(fig, 420), "radar_ies")
            st.caption(f"{linha['CATEGORIA']} · {linha['REGIAO']}")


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


# ----------------------------- Agrupamentos ----------------------------------
@st.cache_data(show_spinner="Agrupando…")
def agrupar(X: pd.DataFrame, metodo: str, k: int, padronizar: bool):
    Z = StandardScaler().fit_transform(X) if padronizar else X.to_numpy()
    modelo = (KMeans(n_clusters=k, n_init=10, random_state=42) if metodo == "K-Means"
              else AgglomerativeClustering(n_clusters=k, linkage="ward"))
    rot = modelo.fit_predict(Z)
    sil = silhouette_score(Z, rot, sample_size=min(len(Z), 3000), random_state=0)
    return rot, float(sil)


@st.cache_data(show_spinner="Calculando diagnóstico…")
def diagnostico_k(X: pd.DataFrame, padronizar: bool, kmax: int = 10) -> pd.DataFrame:
    Z = StandardScaler().fit_transform(X) if padronizar else X.to_numpy()
    linhas = []
    for k in range(2, min(kmax, len(Z) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        sil = silhouette_score(Z, km.labels_, sample_size=min(len(Z), 3000), random_state=0)
        linhas.append({"k": k, "Inércia": km.inertia_, "Silhueta": sil})
    return pd.DataFrame(linhas)


def pagina_agrupamentos(df: pd.DataFrame, ctx: Contexto) -> None:
    pcs = ctx.pcs
    cabecalho("Análise de agrupamentos",
              "Agrupe instituições com perfis parecidos a partir dos componentes principais.")

    c = st.columns([1, 1, 2, 1])
    metodo = c[0].selectbox("Método", ["K-Means", "Hierárquico (Ward)"])
    k = c[1].slider("Número de grupos", 2, 10, 4)
    feats = c[2].multiselect("Variáveis", pcs, default=pcs)
    padronizar = c[3].toggle("Padronizar", value=False,
                             help="Os componentes principais já têm escala comparável; padronizar dá o mesmo peso a todos.")
    if len(feats) < 2:
        st.warning("Selecione pelo menos duas variáveis.")
        return

    base = df.dropna(subset=feats).copy()
    if len(base) <= k + 1:
        st.warning("Há poucas instituições para esse número de grupos. Reduza k ou afrouxe os filtros.")
        return

    rot, sil = agrupar(base[feats], metodo, k, padronizar)
    ordem = pd.Series(rot).value_counts().index.tolist()  # grupo 1 = maior
    nomes = {antigo: f"Grupo {i + 1}" for i, antigo in enumerate(ordem)}
    base["GRUPO"] = pd.Series(rot, index=base.index).map(nomes)
    grupos = sorted(base["GRUPO"].unique(), key=lambda g: int(g.split()[1]))
    cores = {g: PALETA[i % len(PALETA)] for i, g in enumerate(grupos)}
    orden = {"GRUPO": grupos}

    m = st.columns(3)
    with m[0]: kpi("Instituições agrupadas", str(len(base)))
    with m[1]: kpi("Silhueta média", fmt(sil, 2), "perto de 1 = grupos bem separados")
    with m[2]: kpi("Maior grupo", f"{base['GRUPO'].value_counts().iloc[0]}", base["GRUPO"].value_counts().index[0])

    aba1, aba2, aba3, aba4 = st.tabs(["Quantos grupos?", "Dispersão", "Perfil dos grupos", "Composição"])

    with aba1:
        diag = diagnostico_k(base[feats], padronizar)
        e, d_ = st.columns(2)
        with e:
            fig = px.line(diag, x="k", y="Inércia", markers=True, title="Cotovelo (inércia)")
            fig.update_traces(line_color=PALETA[0])
            mostrar(estilizar(fig, 360), "ag_cotovelo")
        with d_:
            fig = px.line(diag, x="k", y="Silhueta", markers=True, title="Silhueta média")
            fig.update_traces(line_color=PALETA[1])
            mostrar(estilizar(fig, 360), "ag_silhueta")
        st.caption("Procure o k em que a inércia deixa de cair rápido e a silhueta é alta. O diagnóstico usa K-Means.")

    with aba2:
        a, b = st.columns(2)
        x = a.selectbox("Eixo X", feats, index=0)
        y = b.selectbox("Eixo Y", feats, index=1)
        fig = px.scatter(base, x=x, y=y, color="GRUPO", color_discrete_map=cores,
                         category_orders=orden, hover_name="NOME_IES",
                         hover_data={"UF": True, "CATEGORIA": True, "GRUPO": False}, opacity=0.8)
        cent = base.groupby("GRUPO")[[x, y]].mean().reset_index()
        fig.add_trace(go.Scatter(
            x=cent[x], y=cent[y], mode="markers+text", text=cent["GRUPO"], textposition="top center",
            marker=dict(symbol="diamond", size=14, color="#1B2A41", line=dict(color="white", width=1.5)),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_hline(y=0, line_dash="dot", line_color="#CBD5E1")
        fig.add_vline(x=0, line_dash="dot", line_color="#CBD5E1")
        mostrar(estilizar(fig, 560), "ag_scatter")

    with aba3:
        e, d_ = st.columns([1, 1.2], gap="large")
        with e:
            st.caption("Valor médio de cada variável por grupo")
            perfil = base.groupby("GRUPO")[feats].mean().loc[grupos]
            lim = float(np.abs(perfil.values).max()) or 1
            fig = px.imshow(perfil, color_continuous_scale=ESCALA, zmin=-lim, zmax=lim,
                            text_auto=".2f", aspect="auto")
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            mostrar(estilizar(fig, 400), "ag_perfil")
        with d_:
            var = st.selectbox("Boxplot da variável", feats,
                               index=feats.index(ctx.comp) if ctx.comp in feats else 0)
            fig = px.box(base, x="GRUPO", y=var, color="GRUPO", color_discrete_map=cores,
                         category_orders=orden, points="outliers", hover_name="NOME_IES")
            fig.update_layout(showlegend=False, xaxis_title=None)
            mostrar(estilizar(fig, 360), "ag_box")

    with aba4:
        e, d_ = st.columns(2, gap="large")
        with e:
            st.caption("Participação de cada grupo em cada estado (%)")
            ct = pd.crosstab(base["UF"], base["GRUPO"], normalize="index")[grupos] * 100
            fig = px.imshow(ct, color_continuous_scale="Teal", aspect="auto", text_auto=".0f")
            fig.update_layout(xaxis_title=None, yaxis_title=None, coloraxis_showscale=False)
            mostrar(estilizar(fig, 700), "ag_uf")
        with d_:
            st.caption("Grupos por categoria administrativa")
            ct = base.groupby(["CATEGORIA", "GRUPO"]).size().reset_index(name="IES")
            fig = px.bar(ct, y="CATEGORIA", x="IES", color="GRUPO", orientation="h",
                         color_discrete_map=cores, category_orders=orden, barmode="stack")
            fig.update_layout(yaxis_title=None)
            mostrar(estilizar(fig, 340), "ag_cat")
        saida = base[["NOME_IES", "UF", "CATEGORIA", *pcs, "GRUPO"]]
        st.download_button("Baixar instituições com grupo (CSV)",
                           saida.to_csv(index=False).encode("utf-8-sig"),
                           "ies_agrupamentos.csv", "text/csv")


def pagina_dados(df: pd.DataFrame, ctx: Contexto) -> None:
    cabecalho("Dados", "Tabela completa com os filtros globais aplicados.")
    busca = st.text_input("Buscar instituição", placeholder="Digite parte do nome")
    d = df[df["NOME_IES"].str.contains(busca, case=False, na=False, regex=False)] if busca else df
    tabela = d[["NOME_IES", "UF", "REGIAO", "CATEGORIA", *ctx.pcs]].sort_values(ctx.comp, ascending=False)
    st.caption(f"{len(tabela)} instituições")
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
        comp = st.selectbox("Componente principal", pcs)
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
