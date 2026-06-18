# =============================================================================
# ATIVIDADE DE DATA SCIENCE: DADOS PÚBLICOS DE EDUCAÇÃO E TECNOLOGIA
# Secretaria fictícia de educação — Análise de indicadores escolares
# =============================================================================
#
# CONTEXTO:
#   Dados públicos são informações coletadas pelo governo e disponibilizadas
#   gratuitamente para qualquer pessoa analisar. Nesta atividade, usamos
#   uma base fictícia inspirada em indicadores reais de escolas públicas.
#
# OBJETIVO:
#   Descobrir se existe relação entre a infraestrutura tecnológica das escolas
#   (internet, laboratório, computadores) e o desempenho dos alunos (IDEB).
#
# BIBLIOTECAS USADAS:
#   - pandas: para ler e manipular tabelas de dados
#   - matplotlib: para criar gráficos
# =============================================================================

import pandas as pd            # Ferramenta para trabalhar com tabelas
import matplotlib.pyplot as plt  # Ferramenta para criar gráficos


# =============================================================================
# ETAPA 2 — Carregar a base de dados
# =============================================================================
# Lemos o arquivo CSV e guardamos na variável "df" (DataFrame = quadro de dados).
# O arquivo precisa estar na mesma pasta que este script.

df = pd.read_csv("dados_publicos_educacao_tecnologia.csv")

# Mostra as 5 primeiras linhas para conferirmos se o arquivo foi lido corretamente.
df.head()


# =============================================================================
# ETAPA 3 — Conhecer a estrutura da base
# =============================================================================
# df.info() mostra o resumo da tabela:
#   - número de linhas (escolas)
#   - número de colunas (características de cada escola)
#   - tipo de dado em cada coluna
#   - se há valores vazios
df.info()

# df.describe() calcula estatísticas automáticas das colunas numéricas.
df.describe(include="all")

# PERGUNTAS PARA OS ALUNOS:
# - Quantas escolas existem na base?
# - Quantos municípios aparecem?
# - Quantos estados aparecem?
# - Quais colunas são numéricas?
# - Quais colunas são categóricas (texto como "Sim"/"Não")?


# =============================================================================
# ETAPA 4 — Calcular indicadores gerais
# =============================================================================
# Calculamos os principais números da base para ter uma visão geral.

total_escolas = len(df)                            # Conta o número total de linhas
total_alunos = df["alunos_matriculados"].sum()      # Soma todos os alunos
total_professores = df["professores"].sum()         # Soma todos os professores
media_ideb = df["ideb"].mean()                     # Média do IDEB de todas as escolas
media_aprovacao = df["taxa_aprovacao"].mean()       # Média da taxa de aprovação
media_computadores = df["computadores_alunos"].mean()  # Média de computadores por escola

print("Total de escolas:", total_escolas)
print("Total de alunos:", total_alunos)
print("Total de professores:", total_professores)
print("IDEB médio:", round(media_ideb, 2))
print("Taxa média de aprovação:", round(media_aprovacao, 2), "%")
print("Média de computadores por escola:", round(media_computadores, 2))


# =============================================================================
# ETAPA 5 — Criar indicador: alunos por computador
# =============================================================================
# Vamos criar uma nova coluna que mostra quantos alunos precisam compartilhar
# cada computador. Quanto maior o número, pior a situação de acesso.
#
# Atenção: escolas com 0 computadores gerariam uma divisão por zero (infinito).
# A linha abaixo substitui esses valores infinitos por "vazio" (None).

df["alunos_por_computador"] = df["alunos_matriculados"] / df["computadores_alunos"]

# replace([float("inf")], None) substitui infinito por vazio (sem valor)
df["alunos_por_computador"] = df["alunos_por_computador"].replace([float("inf")], None)

df[["nome_escola", "alunos_matriculados", "computadores_alunos", "alunos_por_computador"]].head()


# =============================================================================
# ETAPA 6 — Gráfico: Escolas por estado
# =============================================================================
# .value_counts() conta quantas escolas existem em cada estado.

escolas_por_estado = df["estado"].value_counts()

escolas_por_estado.plot(kind="bar")
plt.title("Quantidade de escolas por estado")
plt.xlabel("Estado")
plt.ylabel("Quantidade de escolas")
plt.xticks(rotation=0)  # rotation=0 mantém os rótulos na horizontal
plt.show()


# =============================================================================
# ETAPA 7 — Gráfico: Escolas por município
# =============================================================================
escolas_por_municipio = df["municipio"].value_counts()

escolas_por_municipio.plot(kind="bar")
plt.title("Quantidade de escolas por município")
plt.xlabel("Município")
plt.ylabel("Quantidade de escolas")
plt.xticks(rotation=45)  # rotation=45 gira os nomes para não ficarem sobrepostos
plt.show()


# =============================================================================
# ETAPA 8 — Gráfico de pizza: Escolas com e sem internet
# =============================================================================
# Contamos quantas escolas têm ("Sim") e quantas não têm ("Não") internet.

internet = df["possui_internet"].value_counts()

internet.plot(kind="pie", autopct="%1.1f%%")
plt.title("Percentual de escolas com internet")
plt.ylabel("")
plt.show()


# =============================================================================
# ETAPA 9 — Gráfico: IDEB médio — Escolas com x sem laboratório
# =============================================================================
# Agrupamos por "possui_laboratorio_info" (Sim ou Não) e calculamos
# o IDEB médio de cada grupo para ver se há diferença.

ideb_por_laboratorio = df.groupby("possui_laboratorio_info")["ideb"].mean()

ideb_por_laboratorio.plot(kind="bar")
plt.title("IDEB médio por presença de laboratório de informática")
plt.xlabel("Possui laboratório de informática?")
plt.ylabel("IDEB médio")
plt.xticks(rotation=0)
plt.show()


# =============================================================================
# ETAPA 10 — Gráfico: Taxa de aprovação — Escolas com x sem plataforma digital
# =============================================================================
aprovacao_por_plataforma = df.groupby("usa_plataforma_digital")["taxa_aprovacao"].mean()

aprovacao_por_plataforma.plot(kind="bar")
plt.title("Taxa média de aprovação por uso de plataforma digital")
plt.xlabel("Usa plataforma digital?")
plt.ylabel("Taxa de aprovação média")
plt.xticks(rotation=0)
plt.show()


# =============================================================================
# ETAPA 11 — Gráfico de dispersão: Computadores x IDEB
# =============================================================================
# Cada ponto representa uma escola. Se os pontos subirem da esquerda para
# a direita, isso indica que escolas com mais computadores tendem a ter
# IDEB mais alto (correlação positiva).

df.plot(kind="scatter", x="computadores_alunos", y="ideb")
plt.title("Relação entre computadores disponíveis e IDEB")
plt.xlabel("Computadores para alunos")
plt.ylabel("IDEB")
plt.show()


# =============================================================================
# ETAPA 12 — Gráfico de dispersão: Velocidade da internet x IDEB
# =============================================================================
df.plot(kind="scatter", x="velocidade_internet_mbps", y="ideb")
plt.title("Relação entre velocidade da internet e IDEB")
plt.xlabel("Velocidade da internet em Mbps")
plt.ylabel("IDEB")
plt.show()


# =============================================================================
# ETAPA 13 — Gráfico: IDEB médio por município
# =============================================================================
ideb_por_municipio = df.groupby("municipio")["ideb"].mean().sort_values(ascending=False)

ideb_por_municipio.plot(kind="bar")
plt.title("IDEB médio por município")
plt.xlabel("Município")
plt.ylabel("IDEB médio")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# ETAPA 14 — Gráfico: IDEB médio — Escolas Urbanas x Rurais
# =============================================================================
# Este gráfico mostra se há diferença de desempenho entre escolas
# localizadas em áreas urbanas e rurais.

ideb_por_zona = df.groupby("zona")["ideb"].mean()

ideb_por_zona.plot(kind="bar")
plt.title("IDEB médio por zona")
plt.xlabel("Zona")
plt.ylabel("IDEB médio")
plt.xticks(rotation=0)
plt.show()


# =============================================================================
# ETAPA 15 — Identificar escolas prioritárias para investimento
# =============================================================================
# Filtramos as escolas que reúnem múltiplos problemas ao mesmo tempo:
#   - IDEB abaixo de 4.8 (desempenho baixo)
#   - menos de 10 computadores para alunos
#   - sem laboratório de informática
#
# O "&" (e) exige que TODAS as condições sejam verdadeiras ao mesmo tempo.

prioritarias = df[
    (df["ideb"] < 4.8) &
    (df["computadores_alunos"] < 10) &
    (df["possui_laboratorio_info"] == "Não")
]

prioritarias[[
    "nome_escola", "municipio", "estado", "zona",
    "alunos_matriculados", "possui_internet", "computadores_alunos", "ideb"
]]


# =============================================================================
# DESAFIO EXTRA
# =============================================================================

# ── Percentual de escolas com internet por estado ────────────────────────────
# .apply() com lambda aplica um cálculo personalizado em cada grupo de estado.
# (x == "Sim").mean() calcula a proporção de "Sim" (0.0 a 1.0) e
# multiplicamos por 100 para ter a porcentagem.

internet_por_estado = df.groupby("estado")["possui_internet"].apply(
    lambda x: (x == "Sim").mean() * 100
).sort_values(ascending=False)

internet_por_estado.plot(kind="bar")
plt.title("Percentual de escolas com internet por estado")
plt.xlabel("Estado")
plt.ylabel("% com internet")
plt.xticks(rotation=0)
plt.show()


# ── Classificar o nível de tecnologia de cada escola ─────────────────────────
# Criamos uma função que analisa 5 características da escola e atribui
# uma pontuação. Escolas com mais recursos recebem nível "Alto";
# com poucos recursos, nível "Baixo".

def classificar_tecnologia(linha):
    # "linha" representa uma linha (escola) da tabela.
    # Somamos pontos conforme os recursos disponíveis.
    pontos = 0

    if linha["possui_internet"] == "Sim":
        pontos += 1
    if linha["possui_laboratorio_info"] == "Sim":
        pontos += 1
    if linha["usa_plataforma_digital"] == "Sim":
        pontos += 1
    if linha["computadores_alunos"] >= 30:
        pontos += 1
    if linha["velocidade_internet_mbps"] >= 100:
        pontos += 1

    if pontos >= 4:
        return "Alto"
    elif pontos >= 2:
        return "Médio"
    else:
        return "Baixo"

# axis=1 faz o .apply() passar linha por linha (e não coluna por coluna).
df["nivel_tecnologia"] = df.apply(classificar_tecnologia, axis=1)

df[["nome_escola", "nivel_tecnologia", "ideb"]].head()


# ── Comparar nível de tecnologia e IDEB ──────────────────────────────────────
ideb_por_nivel_tecnologia = df.groupby("nivel_tecnologia")["ideb"].mean()

ideb_por_nivel_tecnologia.plot(kind="bar")
plt.title("IDEB médio por nível de tecnologia")
plt.xlabel("Nível de tecnologia")
plt.ylabel("IDEB médio")
plt.xticks(rotation=0)
plt.show()


# ── Ranking de prioridade de investimento ────────────────────────────────────
# Calculamos uma pontuação de prioridade para cada escola.
# Escolas com IDEB baixo, poucos computadores, sem internet e sem laboratório
# recebem pontuação mais alta (mais urgente para investimento).
#
# .clip(lower=0) garante que nenhum valor fique negativo (abaixo de zero).
# .astype(int) converte True/False em 1/0 para o cálculo funcionar.

df["score_prioridade"] = (
    (6 - df["ideb"]) * 2
    + (30 - df["computadores_alunos"]).clip(lower=0) / 10
    + (df["possui_laboratorio_info"] == "Não").astype(int) * 2
    + (df["possui_internet"] == "Não").astype(int) * 2
)

ranking_prioridade = df.sort_values("score_prioridade", ascending=False).head(10)

ranking_prioridade[[
    "nome_escola", "municipio", "estado", "zona",
    "computadores_alunos", "possui_internet", "possui_laboratorio_info",
    "ideb", "score_prioridade"
]]
