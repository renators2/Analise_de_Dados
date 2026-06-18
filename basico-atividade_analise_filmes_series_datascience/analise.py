# =============================================================================
# ATIVIDADE DE DATA SCIENCE: ANÁLISE DE FILMES E SÉRIES
# Plataforma fictícia: CineStream
# =============================================================================
#
# O QUE É ESTE ARQUIVO?
#   Este é um arquivo Python (.py). Ele contém instruções que o computador
#   executa uma por uma, de cima para baixo.
#   Você pode rodar este código no Google Colab, no Jupyter Notebook ou
#   diretamente no VS Code.
#
# O QUE É DATA SCIENCE?
#   Data Science (Ciência de Dados) usa programação para analisar grandes
#   conjuntos de dados e descobrir informações úteis.
#   Nesta atividade, vamos analisar um catálogo de filmes e séries.
#
# O QUE SÃO AS BIBLIOTECAS (import)?
#   Bibliotecas são conjuntos de ferramentas prontas que outras pessoas
#   criaram para facilitar nosso trabalho. Basta "importar" e usar.
#   - pandas: lê tabelas e faz cálculos com dados
#   - matplotlib: cria gráficos
# =============================================================================

import pandas as pd            # Ferramenta para trabalhar com tabelas de dados
import matplotlib.pyplot as plt  # Ferramenta para criar gráficos


# =============================================================================
# ETAPA 2 — Carregar a base de dados
# =============================================================================
# pd.read_csv() lê um arquivo .csv (planilha de texto separado por vírgulas)
# e transforma em uma tabela chamada "df" (abreviação de DataFrame — quadro de dados).
# O arquivo CSV precisa estar na mesma pasta que este script.

df = pd.read_csv("catalogo_filmes_series.csv")

# df.head() mostra as 5 primeiras linhas da tabela para conferirmos como ela é.
df.head()


# =============================================================================
# ETAPA 3 — Conhecer a estrutura da base
# =============================================================================
# df.info() mostra:
#   - quantas linhas e colunas existem
#   - o tipo de cada coluna (número inteiro, número decimal, texto, data...)
#   - se há valores vazios (células em branco)
df.info()

# df.describe() calcula estatísticas básicas das colunas numéricas:
# mínimo, máximo, média, mediana, etc.
df.describe(include="all")

# PERGUNTAS PARA OS ALUNOS:
# - Quantos títulos existem na base?
# - Quantas colunas existem?
# - Quais colunas são numéricas?
# - Quais colunas são categóricas (textos)?
# - A base possui dados ausentes (vazios)?


# =============================================================================
# ETAPA 4 — Converter a coluna de data
# =============================================================================
# Quando o Python lê o CSV, ele interpreta datas como texto simples ("2026-01-04").
# Precisamos dizer que aquela coluna é uma DATA de verdade para que possamos
# trabalhar com ela corretamente (ex.: calcular diferença entre datas).

df["data_entrada_catalogo"] = pd.to_datetime(df["data_entrada_catalogo"])

# Rodando df.info() novamente, vemos que a coluna mudou de "str" para "datetime".
df.info()


# =============================================================================
# ETAPA 5 — Calcular indicadores gerais
# =============================================================================
# Vamos calcular os principais números do catálogo.
#
# len(df) conta o número total de linhas (títulos) na tabela.
# df[df["tipo"] == "Filme"] filtra só as linhas onde o tipo é "Filme".
#   (o "==" compara valores; um "=" seria uma atribuição — são coisas diferentes!)

total_titulos = len(df)
total_filmes = len(df[df["tipo"] == "Filme"])
total_series = len(df[df["tipo"] == "Série"])

# .mean() calcula a média de uma coluna numérica.
nota_media = df["nota_usuarios"].mean()
duracao_media = df["duracao_min"].mean()

# .sum() soma todos os valores de uma coluna.
visualizacoes_total = df["visualizacoes_milhares"].sum()

# round(numero, 2) arredonda para 2 casas decimais (ex.: 8.0782 → 8.08).
print("Total de títulos:", total_titulos)
print("Total de filmes:", total_filmes)
print("Total de séries:", total_series)
print("Nota média:", round(nota_media, 2))
print("Duração média:", round(duracao_media, 2), "minutos")
print("Total de visualizações:", visualizacoes_total, "milhares")


# =============================================================================
# ETAPA 6 — Gráfico de pizza: Filmes x Séries
# =============================================================================
# .value_counts() conta quantas vezes cada valor aparece na coluna.
# Ex.: {"Filme": 26, "Série": 24}

conteudos_por_tipo = df["tipo"].value_counts()

# .plot(kind="pie") cria um gráfico de pizza.
# autopct="%1.1f%%" exibe a porcentagem dentro de cada fatia do gráfico.
conteudos_por_tipo.plot(kind="pie", autopct="%1.1f%%")
plt.title("Distribuição do catálogo por tipo")
plt.ylabel("")  # Remove o rótulo do eixo Y (ficaria feio em gráfico de pizza)
plt.show()      # Exibe o gráfico na tela


# =============================================================================
# ETAPA 7 — Gráfico de barras: Gêneros mais frequentes
# =============================================================================
# Aqui contamos quantos títulos existem em cada gênero
# e mostramos em um gráfico de barras (cada barra é um gênero).

generos = df["genero"].value_counts()

generos.plot(kind="bar")
plt.title("Quantidade de títulos por gênero")
plt.xlabel("Gênero")       # Rótulo do eixo horizontal (X)
plt.ylabel("Quantidade")   # Rótulo do eixo vertical (Y)
plt.xticks(rotation=45)    # Gira os nomes 45 graus para não ficarem sobrepostos
plt.show()


# =============================================================================
# ETAPA 8 — Gráfico de barras: Nota média por gênero
# =============================================================================
# .groupby("genero") agrupa as linhas pelo valor do gênero.
# ["nota_usuarios"].mean() calcula a média da nota dentro de cada grupo.
# .sort_values(ascending=False) ordena do maior para o menor valor.

nota_por_genero = df.groupby("genero")["nota_usuarios"].mean().sort_values(ascending=False)

nota_por_genero.plot(kind="bar")
plt.title("Nota média por gênero")
plt.xlabel("Gênero")
plt.ylabel("Nota média")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# ETAPA 9 — Gráfico de barras: Visualizações por gênero
# =============================================================================
# Agora somamos o total de visualizações por gênero para ver quais
# tipos de conteúdo são mais assistidos na plataforma.

visualizacoes_por_genero = (
    df.groupby("genero")["visualizacoes_milhares"].sum().sort_values(ascending=False)
)

visualizacoes_por_genero.plot(kind="bar")
plt.title("Visualizações por gênero")
plt.xlabel("Gênero")
plt.ylabel("Visualizações em milhares")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# ETAPA 10 — Gráfico de barras: Produções por país
# =============================================================================
titulos_por_pais = df["pais"].value_counts()

titulos_por_pais.plot(kind="bar")
plt.title("Quantidade de títulos por país")
plt.xlabel("País")
plt.ylabel("Quantidade")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# ETAPA 11 — Gráfico de linha: Evolução de lançamentos por ano
# =============================================================================
# Agrupamos por ano de lançamento e contamos quantos títulos há em cada ano.
# .size() conta o número de linhas em cada grupo.
# O gráfico de linha é ótimo para mostrar evolução ao longo do tempo.

lancamentos_por_ano = df.groupby("ano_lancamento").size()

# marker="o" coloca um círculo em cada ponto do gráfico.
lancamentos_por_ano.plot(kind="line", marker="o")
plt.title("Quantidade de títulos por ano de lançamento")
plt.xlabel("Ano de lançamento")
plt.ylabel("Quantidade")
plt.show()


# =============================================================================
# ETAPA 12 — Gráfico de dispersão: Duração x Nota
# =============================================================================
# Um gráfico de dispersão (scatter) representa cada título como um ponto.
# O eixo X é a duração e o eixo Y é a nota.
# Se os pontos formarem uma linha diagonal, existe correlação entre as variáveis.
# Se estiverem espalhados aleatoriamente, provavelmente não há relação.

df.plot(kind="scatter", x="duracao_min", y="nota_usuarios")
plt.title("Relação entre duração e nota dos usuários")
plt.xlabel("Duração em minutos")
plt.ylabel("Nota dos usuários")
plt.show()


# =============================================================================
# ETAPA 13 — Gráfico de dispersão: Visualizações x Nota
# =============================================================================
# Verificamos se os títulos mais assistidos também são os mais bem avaliados.

df.plot(kind="scatter", x="visualizacoes_milhares", y="nota_usuarios")
plt.title("Relação entre visualizações e nota dos usuários")
plt.xlabel("Visualizações em milhares")
plt.ylabel("Nota dos usuários")
plt.show()


# =============================================================================
# ETAPA 14 — Top 10 títulos mais bem avaliados
# =============================================================================
# .sort_values("nota_usuarios", ascending=False) ordena da maior para a menor nota.
# ascending=False significa "decrescente" (do maior para o menor).
# .head(10) pega apenas as primeiras 10 linhas do resultado.

top_10_notas = df.sort_values("nota_usuarios", ascending=False).head(10)

# Mostramos apenas as colunas relevantes para facilitar a leitura.
top_10_notas[["titulo", "tipo", "genero", "pais", "nota_usuarios", "visualizacoes_milhares"]]


# =============================================================================
# ETAPA 15 — Top 10 títulos mais assistidos
# =============================================================================
top_10_visualizacoes = df.sort_values("visualizacoes_milhares", ascending=False).head(10)

top_10_visualizacoes[["titulo", "tipo", "genero", "pais", "nota_usuarios", "visualizacoes_milhares"]]


# =============================================================================
# DESAFIO EXTRA
# =============================================================================

# ── Nota média por tipo de conteúdo (Filme x Série) ──────────────────────────
nota_por_tipo = df.groupby("tipo")["nota_usuarios"].mean()

nota_por_tipo.plot(kind="bar")
plt.title("Nota média por tipo de conteúdo")
plt.xlabel("Tipo")
plt.ylabel("Nota média")
plt.show()


# ── Criar faixa de avaliação ─────────────────────────────────────────────────
# Vamos criar uma nova coluna que classifica cada título em três faixas
# de avaliação com base na nota.
#
# "def" serve para criar uma função personalizada.
# A função recebe uma nota como entrada e retorna uma faixa como saída.
# "if/elif/else" é uma estrutura de decisão: "se ... senão se ... senão ..."

def classificar_nota(nota):
    if nota >= 8.5:
        return "Alta avaliação"
    elif nota >= 7.5:
        return "Média avaliação"
    else:
        return "Baixa avaliação"

# .apply() aplica a função em cada valor da coluna "nota_usuarios", linha por linha.
# O resultado é salvo em uma nova coluna chamada "faixa_nota".
df["faixa_nota"] = df["nota_usuarios"].apply(classificar_nota)

df[["titulo", "nota_usuarios", "faixa_nota"]].head()


# ── Recomendar os 5 melhores títulos ─────────────────────────────────────────
# Criamos uma pontuação combinada usando nota (peso 70%) e popularidade (peso 30%).
# Para colocar as visualizações na mesma escala da nota, dividimos pelo valor máximo.
# Isso se chama "normalização" — uma técnica comum em Data Science.

df["score_recomendacao"] = (
    df["nota_usuarios"] * 0.7
    + (df["visualizacoes_milhares"] / df["visualizacoes_milhares"].max()) * 3
)

recomendados = df.sort_values("score_recomendacao", ascending=False).head(5)

recomendados[[
    "titulo", "tipo", "genero",
    "nota_usuarios", "visualizacoes_milhares", "score_recomendacao"
]]
