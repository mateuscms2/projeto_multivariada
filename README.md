# Painel interativo de desempenho de cursos de Nutrição em IES públicas

**Universidade Federal de Goiás – Instituto de Matemática e Estatística**
Bacharelado em Estatística · Disciplina: Análise Multivariada · Goiânia, dezembro de 2026

Análise de Componentes Principais (ACP) e de Agrupamentos sobre indicadores de trajetória do Censo da Educação Superior (INEP), coorte de ingressantes de 2020 acompanhada até 2024.

| | |
|---|---|
| **Discentes** | Eduardo Fernandes de Castro, Lucas Pereira Ramos Barboza, Mateus Carneiro Martins dos Santos, Vitor Miguel Santos Oliveira |
| **Docente** | Renato Rodrigues Silva |
| **Repositório** | https://github.com/mateuscms2/projeto_multivariada |

## Sumário

1. [Introdução](#1-introdução)
2. [Dados](#2-dados)
3. [Metodologia](#3-metodologia)
4. [Estrutura do repositório](#4-estrutura-do-repositório)
5. [Instalação](#5-instalação)
6. [Execução](#6-execução)
7. [Funcionalidades do painel](#7-funcionalidades-do-painel)
8. [Exemplos de uso](#8-exemplos-de-uso)
9. [Limitações e observações](#9-limitações-e-observações)
10. [Apêndices](#apêndice-a--gerar-escores_mapacsv)
11. [Referências](#referências)

---

## 1. Introdução

Este é o manual de utilização da aplicação desenvolvida como Projeto Final da disciplina de Análise Multivariada. Ela foi implementada em **Python** com **Streamlit** (`app.py`) e permite explorar, de forma interativa, o desempenho de cursos de graduação em **Nutrição** de instituições públicas de ensino superior (federais, estaduais e municipais), com base em indicadores de trajetória dos estudantes.

### Problema abordado

Cada curso é descrito por cinco taxas que acompanham o destino dos ingressantes de uma mesma coorte: permanência, conclusão e desistência (acumuladas) e conclusão e desistência no ano. Essas taxas são correlacionadas entre si, o que dificulta comparar cursos olhando uma variável por vez. O projeto **resume os cinco indicadores em poucos componentes principais** e usa os escores para:

- comparar cursos de Nutrição entre si, em um espaço de dimensão reduzida;
- comparar UF, regiões e categorias administrativas, por meio de mapa, gráficos e tabelas;
- localizar uma instituição específica na distribuição de cada indicador original;
- **agrupar** cursos com trajetórias parecidas (K-Means e agrupamento hierárquico) e descrever o perfil de cada grupo.

### Métodos multivariados

- **ACP (PCA)** sobre as variáveis padronizadas ([Seção 3](#3-metodologia));
- **Análise de agrupamentos**: K-Means e hierárquicos aglomerativos (ligação simples, completa, média e Ward), aplicados aos dois primeiros componentes ou às variáveis originais ([Seção 3.6](#36-análise-de-agrupamentos)).

### O painel em uma olhada

| Página | O que mostra |
|---|---|
| Visão geral | Indicadores-resumo, média do componente por UF, distribuição por categoria e rankings de maiores e menores escores. |
| Mapa e instituições | Mapa do Brasil com média por UF e um marcador por instituição; seleção de estados e perfil individual. |
| Distribuições | Boxplots, violinos e mapa de calor dos escores por estado, região e categoria. |
| Boxplots | Distribuição das cinco variáveis originais, com busca e destaque de instituições. |
| Agrupamentos | K-Means e métodos hierárquicos, com diagnóstico do número de grupos, perfis, dendrograma e heatmap. |
| Dados | Tabela completa com busca e download em CSV. |

### Público-alvo

Estudantes, docentes e gestores interessados em comparar a trajetória acadêmica em cursos de Nutrição. Não é preciso saber programar para *usar* o painel; conhecimentos básicos de terminal são necessários apenas para a instalação.

---

## 2. Dados

### Fonte

*Indicadores de Trajetória dos Alunos nos Cursos de Graduação*, publicados pelo INEP a partir do Censo da Educação Superior (2020–2024). O arquivo original (`indicadores_trajetoria_educacao_superior_2020_2024.xlsx`, cerca de 27 MB), uma cópia `.ods`, o dicionário de variáveis e o arquivo `md5` acompanham o repositório em `indicadores_trajetoria_es_2020_2024/`.

### Recorte analisado

A base original tem mais de 174 mil linhas (cursos de todas as áreas, coortes e anos). Filtros aplicados em `codigo.py` e `analise_multivariada.ipynb`:

| Filtro | Critério | Observações restantes |
|---|---|---|
| Curso | `NO_CURSO` = "NUTRIÇÃO" (após `strip` e caixa alta) | — |
| Categoria administrativa | `TP_CATEGORIA_ADMINISTRATIVA` ∈ {1, 2, 3} (federal, estadual, municipal) | — |
| Coorte e ano de referência | `NU_ANO_INGRESSO` = 2020 e `NU_ANO_REFERENCIA` = 2024 | **68** |

A base tratada (`dados_tratados.xlsx`) tem **68 cursos**, todos presenciais, em **63 municípios** e **24 UF** (não há cursos nas UF RO, AP e RR). Por categoria: **54 federais**, **11 estaduais** e **3 municipais**.

### Identificador de curso

Algumas instituições oferecem o curso em mais de um município (UFS, UFPI, UFV, UFRN, UFES, UFJF, UFBA, UFPE, UFRJ e UNIRIO). Por isso a unidade de análise é o par instituição–município. Foi criada a variável `IES_MUNICIPIO`, no formato:

```
NOME DA IES-CÓDIGO DO MUNICÍPIO-Tn
```

em que `Tn` numera cursos distintos da mesma IES no mesmo município. Nos dados atuais, 67 identificadores terminam em `T1` e apenas um em `T2`: a UNIRIO tem dois cursos de Nutrição no município do Rio de Janeiro (código 3304557). Esse identificador é a chave de ligação entre os arquivos do painel.

### Variáveis

Todas são percentuais de ingressantes da coorte.

| Sigla | Nome | Definição (dicionário do INEP) |
|---|---|---|
| `TAP` | Taxa de Permanência | Ingressantes com vínculo ativo no curso no ano de referência. |
| `TCA` | Taxa de Conclusão Acumulada | Ingressantes que concluíram o curso até o ano de referência. |
| `TDA` | Taxa de Desistência Acumulada | Ingressantes que desistiram do curso até o ano de referência. |
| `TCAN` | Taxa de Conclusão Anual | Ingressantes que concluíram o curso *no* ano de referência. |
| `TADA` | Taxa de Desistência Anual | Ingressantes que desistiram do curso *no* ano de referência. |

Estatísticas descritivas (n = 68, valores em %):

| | Média | Desvio-padrão | Mín. | Mediana | Máx. |
|---|---:|---:|---:|---:|---:|
| `TAP` | 35,23 | 23,42 | 0,00 | 26,21 | 96,55 |
| `TCA` | 31,17 | 21,09 | 0,00 | 31,05 | 75,41 |
| `TDA` | 33,60 | 16,00 | 3,45 | 32,25 | 77,08 |
| `TCAN` | 22,62 | 19,49 | 0,00 | 18,14 | 75,00 |
| `TADA` | 5,29 | 8,07 | 0,00 | 2,90 | 42,86 |

### Arquivos auxiliares do painel

Ambos já estão no repositório, então o mapa **não** depende da internet:

- `estados_brasil.geojson`: contornos das 27 UF (sigla em `abbrev_state`, nome em `nome`);
- `municipios_ies.csv`: latitude e longitude dos 63 municípios com curso na base (`codigo_ibge`, `municipio`, `latitude`, `longitude`), usadas para posicionar os marcadores.

---

## 3. Metodologia

### 3.1 Etapas do pipeline

1. **Importação:** leitura da planilha do INEP sem cabeçalho (`header=None`), pois as primeiras linhas têm imagens e textos institucionais.
2. **Limpeza:** descarte das 8 primeiras linhas, uso da seguinte como cabeçalho e aplicação dos filtros acima.
3. **Verificação de duplicidade:** checagem das IES repetidas; correspondem a municípios diferentes (exceção: UNIRIO, com dois cursos no mesmo município, `T1` e `T2`).
4. **Seleção de variáveis:** `TAP`, `TCA`, `TDA`, `TCAN` e `TADA`.
5. **Valores ausentes:** nenhum nas cinco variáveis.
6. **Padronização:** `StandardScaler` (média 0, desvio-padrão 1).
7. **ACP:** `sklearn.decomposition.PCA` com todos os componentes.
8. **Exportação** dos arquivos consumidos pelo painel ([Seção 4](#4-estrutura-do-repositório)).
9. **Agrupamento:** feito no próprio painel, sobre os escores ou sobre as variáveis originais.

### 3.2 Justificativa das principais decisões

- **Por que ACP?** As cinco taxas descrevem o mesmo fenômeno e são correlacionadas. A ACP as substitui por combinações lineares não correlacionadas, ordenadas por variância explicada, representando a maior parte da informação em duas ou três dimensões.
- **Por que padronizar?** Os desvios-padrão variam de 8,07 a 23,42; sem padronização, as variáveis de maior variância dominariam os primeiros componentes. Equivale a fazer a ACP sobre a matriz de correlação.
- **Por que Nutrição e instituições públicas?** Mantém a comparação entre cursos homogêneos quanto à área e ao regime de financiamento.
- **Por que uma coorte (2020) e um ano de referência (2024)?** Os indicadores só são comparáveis quando medem o mesmo ponto da trajetória.
- **Por que IES–município?** Campi em cidades diferentes podem ter trajetórias distintas; agregá-los esconderia essa variação.

### 3.3 Correlações

| | `TAP` | `TCA` | `TDA` | `TCAN` | `TADA` |
|---|---:|---:|---:|---:|---:|
| `TAP` | 1,00 | −0,75 | −0,48 | −0,43 | −0,13 |
| `TCA` | −0,75 | 1,00 | −0,23 | 0,72 | −0,21 |
| `TDA` | −0,48 | −0,23 | 1,00 | −0,33 | 0,47 |
| `TCAN` | −0,43 | 0,72 | −0,33 | 1,00 | −0,28 |
| `TADA` | −0,13 | −0,21 | 0,47 | −0,28 | 1,00 |

### 3.4 Variância explicada

| Componente | Variância explicada | Acumulada |
|---|---:|---:|
| PC1 | 46,71% | 46,71% |
| PC2 | 35,34% | 82,05% |
| PC3 | 11,97% | 94,03% |
| PC4 | 5,97% | 100,00% |
| PC5 | ≈ 0 | 100,00% |

> [!WARNING]
> **Por que o PC5 é nulo?** Para todos os 68 cursos, `TAP + TCA + TDA = 100%`: cada ingressante está, no ano de referência, permanecendo, concluído ou desistente. Há uma dependência linear exata entre três das cinco variáveis e a matriz de correlação tem posto 4. O PC5 tem variância da ordem de 10⁻¹⁶ e não carrega informação. Por isso o painel **não oferece PC3, PC4 e PC5** nos seletores e trabalha com **PC1 e PC2**. Os escores PC3 a PC5 continuam gravados em `escores_mapa.csv`.

Os dois primeiros componentes retêm 82,05% da variância; os três primeiros, 94,03%.

![Biplot da ACP (PC1 × PC2)](imgs/biplot.png)

### 3.5 Cargas e interpretação

| | PC1 | PC2 | PC3 | PC4 |
|---|---:|---:|---:|---:|
| `TAP` | −0,447 | −0,530 | 0,213 | 0,188 |
| `TCA` | 0,625 | 0,084 | 0,094 | −0,488 |
| `TDA` | −0,169 | 0,664 | −0,436 | 0,368 |
| `TCAN` | 0,571 | −0,099 | 0,275 | 0,767 |
| `TADA` | −0,235 | 0,512 | 0,825 | −0,054 |

- **PC1 (46,7%) — eixo de conclusão.** Cargas positivas em `TCA` (0,62) e `TCAN` (0,57) e negativa em `TAP` (−0,45). Escores **altos**: a coorte já concluiu; **baixos**: boa parte ainda está matriculada.
- **PC2 (35,3%) — eixo de desistência.** Cargas positivas em `TDA` (0,66) e `TADA` (0,51) e negativa em `TAP` (−0,53). Escores **altos**: maior evasão; **baixos**: maior retenção do estudante.
- **PC3 (12,0%).** Contrapõe `TADA` (0,82) a `TDA` (−0,44): desistência *recente* versus *acumulada*.
- **PC4 (6,0%).** Contrapõe `TCAN` (0,77) a `TCA` (−0,49): conclusão no último ano versus acumulada.

> [!NOTE]
> **Sinal dos componentes.** O sinal de um componente é arbitrário: inverter todas as cargas (e os escores) descreve a mesma estrutura. Em `escores_mapa.csv` o sinal do PC4 é oposto ao do notebook. O sinal de PC1 e PC2, usados no painel, coincide com o do notebook.

### 3.6 Análise de agrupamentos

A página *Agrupamentos* agrupa os cursos que estão no recorte dos filtros globais.

| Elemento | Descrição |
|---|---|
| Base utilizada | *Componentes principais* (PC1 e PC2, sem padronizar por padrão) ou *Variáveis originais* (`TAP`, `TCA`, `TDA`, `TCAN`, `TADA`, padronizadas por padrão). |
| Método | K-Means (`n_init=10`, `random_state=42`) ou hierárquico aglomerativo, distância euclidiana, ligação *Single*, *Complete*, *Average* ou *Ward*. |
| Número de grupos *k* | Controle de 2 a 10 (padrão 4). |
| Variáveis | Pelo menos duas, entre as disponíveis na base escolhida. |
| Padronizar | Chave que aplica `StandardScaler` antes de agrupar. |

Os grupos são numerados por tamanho (o *Grupo 1* é o maior). Indicadores de qualidade:

- **silhueta média** (próxima de 1: grupos bem separados; próxima de 0: sobrepostos);
- **correlação cofenética** (só hierárquicos): quão fielmente a árvore preserva as distâncias originais;
- **cotovelo** (inércia do K-Means) e **silhueta por método** para k = 2, …, 10.

> [!WARNING]
> Com 68 cursos, os resultados dependem fortemente do método e de *k*. A ligação *Single*, por exemplo, tende a formar um grupo gigante e vários grupos de um curso (encadeamento), com silhuetas baixas. Os grupos descrevem perfis semelhantes na amostra; não são classes "reais".

---

## 4. Estrutura do repositório

```
projeto_multivariada/
|-- app.py                     # Painel Streamlit (versão atual, 6 páginas)
|-- apresentacao.py            # Versão inicial do painel (obsoleta; não usar)
|-- codigo.py                  # Tratamento dos dados (script em células "# %%")
|-- analise_multivariada.ipynb # Tratamento + ACP + gráficos exploratórios
|-- agrupamento.ipynb          # Arquivo vazio (agrupamento está no app.py)
|-- requirements.txt           # Pacotes necessários
|-- dados_tratados.xlsx        # Base filtrada (68 cursos) com IES_MUNICIPIO
|-- dados_boxplot.csv          # TAP, TCA, TDA, TCAN, TADA por IES_MUNICIPIO
|-- escores_mapa.csv           # Escores PC1-PC5, UF e categoria por IES_MUNICIPIO
|-- estados_brasil.geojson     # Contornos das 27 UF (mapa)
|-- municipios_ies.csv         # Latitude/longitude dos 63 municípios
|-- imgs/                      # Figuras deste README
|-- .gitignore
`-- indicadores_trajetoria_es_2020_2024/
    |-- indicadores_trajetoria_educacao_superior_2020_2024.xlsx  # Base do INEP
    |-- indicadores_trajetoria_educacao_superior_2020_2024.ods
    |-- Dicionário_acompanhamento_trajetória.docx                # Dicionário
    `-- md5_indicadores_trajetoria_educacao_superior_2020_2024.txt
```

| Arquivo | Função |
|---|---|
| `app.py` | Painel Streamlit. Lê `escores_mapa.csv`, `dados_tratados.xlsx`, `municipios_ies.csv`, `estados_brasil.geojson` e `dados_boxplot.csv` por caminho relativo à própria pasta. Também importa o notebook `analise_multivariada.ipynb` (ver [Seção 9](#9-limitações-e-observações)). |
| `apresentacao.py` | Primeira versão do painel. Substituída pelo `app.py`, depende de `geobr` (fora do `requirements.txt`) e **não deve ser usada**. |
| `codigo.py` | Importa, limpa e filtra a base do INEP; cria `IES_MUNICIPIO`; grava `dados_tratados.xlsx`. |
| `analise_multivariada.ipynb` | Repete o tratamento e faz padronização, ACP, correlograma, biplot (com siglas das IES) e boxplots; grava `dados_boxplot.csv`. |
| `agrupamento.ipynb` | Vazio. O agrupamento foi implementado no `app.py`. |
| `dados_tratados.xlsx` | Base filtrada: 68 linhas, 33 colunas (31 originais mais `T` e `IES_MUNICIPIO`). |
| `dados_boxplot.csv` | Valores originais das cinco taxas por curso; entrada da página *Boxplots*. |
| `escores_mapa.csv` | Entrada principal: `IES_MUNICIPIO`, `TP_CATEGORIA_ADMINISTRATIVA`, `UF`, `PC1`–`PC5`. |
| `estados_brasil.geojson` | Geometria das UF para o mapa. |
| `municipios_ies.csv` | Coordenadas dos municípios, para os marcadores. |
| `requirements.txt` | Pacotes Python necessários. |

---

## 5. Instalação

### Pré-requisitos

- **Python 3.11 ou superior**;
- **Git** (ou download do repositório em `.zip`);
- navegador web moderno;
- internet é desejável só para carregar a fonte tipográfica do painel; sem ela, usa-se a fonte do sistema. O mapa **não** depende da internet.

### Passo a passo

**1. Clonar o repositório**

```bash
git clone https://github.com/mateuscms2/projeto_multivariada.git
cd projeto_multivariada
```

**2. Criar e ativar um ambiente virtual** (recomendado)

```bash
# Windows (PowerShell)
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

**3. Instalar as dependências**

```bash
pip install -r requirements.txt
```

**4. Conferir a instalação**

```bash
streamlit --version
python -c "import pandas, sklearn, scipy, plotly, seaborn, import_ipynb; print('ok')"
```

> [!IMPORTANT]
> O `requirements.txt` precisa conter **todos** os pacotes abaixo. Se tiver apenas `streamlit`, `pandas`, `numpy`, `plotly` e `scikit-learn`, o painel falha ao iniciar com `ModuleNotFoundError` (faltam `scipy`, `matplotlib`, `seaborn`, `import_ipynb` e `openpyxl`).

| Pacote | Uso |
|---|---|
| `streamlit` (≥ 1.50) | Interface web. |
| `pandas`, `numpy` | Manipulação de dados. |
| `scikit-learn` | Padronização, ACP, K-Means e silhueta. |
| `scipy` | Agrupamento hierárquico, dendrograma e correlação cofenética. |
| `plotly` | Gráficos interativos e mapa. |
| `matplotlib`, `seaborn` | Dendrograma no painel; gráficos do notebook. |
| `openpyxl` | Leitura de planilhas `.xlsx`. |
| `import_ipynb` | Permite ao `app.py` importar o notebook. |
| `ipykernel` | Execução dos notebooks no VS Code ou Jupyter. |

---

## 6. Execução

### Executar o painel

Com o ambiente ativado e **dentro da pasta do projeto**:

```bash
streamlit run app.py
```
ou

```bash
python -m streamlit run app.py
```

O Streamlit abre o painel no navegador; caso contrário, acesse http://localhost:8501. Para encerrar, `Ctrl+C` no terminal.

> [!NOTE]
> **Primeira abertura mais lenta.** Ao iniciar, o `app.py` importa o notebook `analise_multivariada.ipynb`, executando suas células, inclusive a leitura da planilha do INEP (27 MB). A primeira abertura leva cerca de 30 s e imprime no terminal as contagens do tratamento (68 linhas, 31 colunas). Depois, o painel responde normalmente. A pasta `indicadores_trajetoria_es_2020_2024/` precisa estar presente.

### Reproduzir a análise (opcional)

Os arquivos `escores_mapa.csv`, `dados_boxplot.csv`, `municipios_ies.csv` e `estados_brasil.geojson` já estão no repositório, então **não é preciso refazer a análise para usar o painel**. Para reproduzi-la:

1. Abra `analise_multivariada.ipynb` no VS Code ou Jupyter e execute todas as células em ordem (grava `dados_boxplot.csv`).
2. Ou execute `codigo.py` para gerar só `dados_tratados.xlsx`.
3. Para regenerar `escores_mapa.csv`, use o [Apêndice A](#apêndice-a--gerar-escores_mapacsv).

---

## 7. Funcionalidades do painel

### 7.1 Menu lateral e filtros globais

A barra lateral traz o menu das seis páginas e os **filtros globais**, válidos para todas elas:

- **Componente principal:** **PC1** ou **PC2**.
- **Região:** seleção múltipla (Norte, Nordeste, Centro-Oeste, Sudeste, Sul); todas marcadas por padrão.
- **Categoria administrativa:** **Pública federal** (54 cursos), **Pública estadual** (11) e **Pública municipal** (3); todas marcadas por padrão.
- **Mínimo de IES por estado:** controle de 1 a 20; remove UF com menos instituições que o valor escolhido.

Se os filtros não deixarem nenhuma instituição, o painel avisa e pede para ajustar a barra lateral.

### 7.2 Visão geral

Cinco indicadores (instituições, estados, média, mediana e desvio-padrão do componente) e três blocos: **média por estado** (barras na escala divergente centrada em zero), **distribuição por categoria** (histogramas sobrepostos com boxplot marginal) e **10 maiores e 10 menores escores**.

### 7.3 Mapa e instituições

- **Mapa coroplético** com a **média do componente por UF**, em escala vermelho–azul centrada em zero: **azul** = escores positivos; **vermelho** = negativos. UF sem instituição nos filtros ficam em cinza.
- **Marcadores laranja**: um por instituição, no seu município. Quando várias ficam no mesmo município, recebem um pequeno deslocamento apenas visual (cerca de 2 km); as coordenadas originais não mudam.
- **Mouse sobre uma UF:** sigla, média, mediana, desvio-padrão, número e nomes das instituições. **Sobre um marcador:** nome, município e escores PC1 e PC2.
- **Seleção:** clicar em uma UF filtra suas instituições (`Shift` para várias); clicar em um marcador abre o perfil. Também há as listas *Estados em foco* e *Instituição para detalhar*.

Abaixo do mapa: quatro indicadores do recorte e três abas: **Instituições** (tabela), **Boxplot** (por estado) e **Perfil da instituição**.

![Mapa do PC1 por UF (federais)](imgs/mapa.png)

*Reprodução da página "Mapa e instituições", gerada a partir dos arquivos do projeto.*

> [!CAUTION]
> **Cuidado ao comparar UF.** Muitas UF têm uma única instituição na categoria selecionada (entre as federais: PA, SP, SC, TO, MA, AL, DF, MT, AC e AM). Média e mediana coincidem e representam um único curso, não um padrão estadual. Use *Mínimo de IES por estado* para destacar UF com mais cursos.

### 7.4 Distribuições

- **Boxplot por estado:** colorir por categoria ou região; mostrar só atípicos ou todas as instituições; estados ordenados pela mediana.
- **Comparar grupos:** boxplot ou violino por categoria ou região.
- **Mapa de calor:** média de PC1 e PC2 por UF.

### 7.5 Boxplots das variáveis originais

Distribuição de `TAP`, `TCA`, `TDA`, `TCAN` e `TADA`, com **um ponto por curso** dentro dos filtros. O campo **Buscar instituição** destaca as escolhidas com um **círculo amarelo** grande em todas as abas (um por município, se houver mais de um).

Abas: **Todas as variáveis**, **Variável por grupo** (estado, categoria ou região) e **Resumo estatístico** (n, média, desvio-padrão, mínimo, quartis e máximo, com botão *Baixar variáveis (CSV)*).

![Boxplots com a UFAM destacada](imgs/boxplots.png)

*Reprodução da página "Boxplots", gerada a partir dos arquivos do projeto.*

### 7.6 Agrupamentos

Siga os controles de cima para baixo: *base*, *método*, número de grupos, variáveis e padronização. Quatro indicadores resumem o resultado (instituições agrupadas, silhueta média, maior grupo e correlação cofenética). Seis abas detalham:

- **Quantos grupos?** Cotovelo (K-Means), silhueta por método para k = 2 a 10 e tabela.
- **Dispersão:** duas variáveis à escolha, grupos coloridos e centros em losango.
- **Perfil dos grupos:** mapa de calor das médias por grupo e boxplot por grupo.
- **Composição:** participação de cada grupo por estado (%) e por categoria; botão *Baixar instituições com grupo (CSV)*.
- **Dendrograma:** árvore do método hierárquico (truncada em 60 ramos); não existe para K-Means.
- **Heatmap:** uma linha por instituição, ordenadas por grupo, com valores padronizados ou originais.

O painel avisa quando há poucas instituições para o *k* escolhido, menos de duas variáveis ou variável constante.

![K-Means com k = 4 sobre PC1 e PC2](imgs/agrupamento.png)

![Dendrograma de Ward sobre PC1 e PC2](imgs/dendrograma.png)

### 7.7 Dados

Tabela completa dos cursos nos filtros globais, ordenada pelo componente escolhido, com busca por nome e botão *Baixar tabela (CSV)*.

---

## 8. Exemplos de uso

Valores obtidos com os dados do repositório e filtros no padrão (todas as regiões e categorias, mínimo de 1 IES), exceto onde indicado.

### Exemplo 1 — Onde a coorte de 2020 mais concluiu o curso?

1. Na barra lateral, escolha **PC1**.
2. Em *Categoria administrativa*, deixe só **Pública federal**.
3. Abra **Mapa e instituições** e passe o mouse sobre as UF.

**Leitura:** entre as federais, as maiores médias de PC1 estão no **PA** (2,96) e em **SP** (2,77), seguidos de **ES** (1,90) e **RN** (1,53): cursos com alta conclusão. As menores estão no **AM** (−3,10), **AC** (−1,64) e **RJ** (−1,27), onde mais estudantes da coorte ainda estão matriculados em 2024. Valor próximo de zero indica situação próxima da média geral.

### Exemplo 2 — Onde a desistência é mais marcante?

1. Mantenha só **Pública federal** e troque o componente para **PC2**.

**Leitura:** o **AM** (3,20) tem a maior média de PC2, seguido de **PE** (1,67), **GO** (0,72) e **SE** (0,71). As menores: **MT** (−2,38), **PI** (−1,94) e **DF** (−1,53). O PC2 combina desistência acumulada e anual com baixa permanência.

### Exemplo 3 — Investigando uma instituição nos indicadores originais

1. Abra a página **Boxplots**.
2. Em *Buscar instituição*, digite "AMAZONAS" e selecione **UNIVERSIDADE FEDERAL DO AMAZONAS**.
3. Localize o círculo amarelo em cada boxplot.

**Leitura:** a UFAM tem `TAP` = 42,86%, `TCA` = 0%, `TDA` = 57,14%, `TCAN` = 0% e `TADA` = 42,86%. O destaque fica no extremo superior de `TADA` (máximo da amostra; mediana 2,90%) e no inferior de `TCA` e `TCAN`. Isso explica o PC2 extremo (3,20) e o PC1 muito negativo (−3,10): o boxplot mostra *quais* variáveis originais produzem o resultado.

### Exemplo 4 — Comparando categorias

Deixe só **Pública estadual**, com PC1. Em SP há 3 cursos (média 2,77); PE (2,27) e PR (1,67, com 3 cursos) também têm médias altas; BA (−2,89), CE (−2,30), MG (−1,67) e RJ (−1,31) têm um curso cada. A categoria **Pública municipal** tem só 3 cursos (2 em SP e 1 em SC); compare com muita cautela.

### Exemplo 5 — Agrupando os cursos

1. Restaure os filtros ao padrão (68 instituições).
2. Em **Agrupamentos**, escolha *Componentes principais*, **K-Means** e *k* = 4.
3. Na aba *Quantos grupos?*, compare as silhuetas.

**Leitura:** com PC1 e PC2, o K-Means com *k* = 4 tem silhueta média de **0,45**, a maior entre *k* = 2 e 10, e grupos de 27, 22, 12 e 7 cursos. Médias das variáveis originais (aba *Perfil dos grupos*):

- **Grupo 1** (27): perfil intermediário, desistência acumulada um pouco acima da média (`TDA` ≈ 41%);
- **Grupo 2** (22): alta permanência (`TAP` ≈ 64%) e baixa desistência;
- **Grupo 3** (12): alta conclusão (`TCA` ≈ 62%, `TCAN` ≈ 53%);
- **Grupo 4** (7): baixa conclusão e alta desistência (`TDA` ≈ 58%, `TADA` ≈ 19%).

Para comparar, Ward com *k* = 4 sobre os mesmos componentes tem silhueta 0,41 e correlação cofenética 0,61; a ligação *Single* gera um grupo de 65 cursos e três de um curso cada (silhueta 0,31), ilustrando o encadeamento.

---

## 9. Limitações e observações

- **Tamanho amostral.** São 68 cursos; muitas UF e a categoria municipal têm um ou dois. Leia médias por UF junto com o número de instituições.
- **Cobertura geográfica.** Não há cursos públicos de Nutrição na coorte nas UF RO, AP e RR (cinza no mapa).
- **Uma coorte e um ano.** Os resultados descrevem os ingressantes de 2020 em 2024; não extrapole para outras coortes.
- **Componentes disponíveis.** O painel usa só PC1 e PC2 (82,05% da variância). O PC5 não tem informação.
- **Agrupamentos exploratórios.** Dependem do método, de *k* e da padronização.
- **Dependência do notebook.** O `app.py` importa `analise_multivariada.ipynb` via `import_ipynb` ao iniciar, o que exige a planilha do INEP no repositório e deixa a primeira abertura lenta. Esse trecho (seção "Agrupamentos" do arquivo) calcula `X1`, `PCs` e `df_agrupado`, mas as páginas usam os dados de `escores_mapa.csv` e `dados_tratados.xlsx`; ele pode ser removido sem alterar os resultados exibidos.
- **Arquivos antigos.** `apresentacao.py` e `agrupamento.ipynb` (vazio) podem ser removidos.

---

## Apêndice A — Gerar `escores_mapa.csv`

Recria o arquivo de escores a partir de `dados_tratados.xlsx`. Reproduz `escores_mapa.csv` (mesma ordem de linhas), a menos do sinal do PC4, que é arbitrário.

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

dados = pd.read_excel("dados_tratados.xlsx")
variaveis = ["TAP", "TCA", "TDA", "TCAN", "TADA"]

# Padronização e ACP
X = dados[variaveis].astype(float)
Z = StandardScaler().fit_transform(X)
escores = PCA().fit_transform(Z)

# Código IBGE da UF -> sigla
uf = {11:"RO",12:"AC",13:"AM",14:"RR",15:"PA",16:"AP",17:"TO",
      21:"MA",22:"PI",23:"CE",24:"RN",25:"PB",26:"PE",27:"AL",
      28:"SE",29:"BA",31:"MG",32:"ES",33:"RJ",35:"SP",41:"PR",
      42:"SC",43:"RS",50:"MS",51:"MT",52:"GO",53:"DF"}

saida = pd.DataFrame({
    "IES_MUNICIPIO": dados["IES_MUNICIPIO"],
    "TP_CATEGORIA_ADMINISTRATIVA": dados["TP_CATEGORIA_ADMINISTRATIVA"],
    "UF": dados["CO_UF"].astype(int).map(uf),
})
for i in range(escores.shape[1]):
    saida[f"PC{i+1}"] = escores[:, i]

saida.to_csv("escores_mapa.csv", index=False, encoding="utf-8-sig")
```

## Apêndice B — Conteúdo do `requirements.txt`

```
streamlit>=1.50
pandas
numpy
scikit-learn
scipy
plotly
matplotlib
seaborn
openpyxl
import_ipynb
ipykernel
```

---

## Referências

- INEP – Instituto Nacional de Estudos e Pesquisas Educacionais Anísio Teixeira. *Indicadores de Trajetória dos Alunos nos Cursos de Graduação, 2020–2024*. Censo da Educação Superior. Brasília: INEP/MEC. https://www.gov.br/inep
- JOHNSON, R. A.; WICHERN, D. W. *Applied Multivariate Statistical Analysis*. 6. ed. Upper Saddle River: Pearson Prentice Hall, 2007.
- ANDERSON, T. W. *An Introduction to Multivariate Statistical Analysis*. 3. ed. Hoboken: John Wiley & Sons, 2003.
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011.
- STREAMLIT. *Streamlit Documentation*. https://docs.streamlit.io
- PLOTLY. *Plotly Python Graphing Library*. https://plotly.com/python/
