# =============================================================================
# ATIVIDADE DE DATA SCIENCE: DASHBOARD DE RECLAMAÇÕES DA OUVIDORIA
# Universidade Fictícia ABC
# =============================================================================
#
# CONTEXTO:
#   Uma ouvidoria é um canal onde alunos registram reclamações, sugestões
#   e solicitações. Nesta atividade, vamos analisar esses registros para
#   identificar os principais problemas e propor melhorias.
#
# OBSERVAÇÃO SOBRE VALORES VAZIOS:
#   Algumas colunas têm células em branco (vazias). Isso é normal:
#   - "data_fechamento" fica vazia quando a reclamação ainda não foi resolvida.
#   - "satisfacao" fica vazia quando o aluno não avaliou o atendimento.
#   Valores vazios não são erros — são informações importantes sobre o dado.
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
# Lemos o CSV e criamos o DataFrame "df".
# O arquivo precisa estar na mesma pasta que este script.

df = pd.read_csv("ouvidoria_reclamacoes.csv")

# Mostra as 5 primeiras linhas para conferir se a leitura está correta.
df.head()


# =============================================================================
# ETAPA 3 — Conhecer a estrutura da base
# =============================================================================
# df.info() lista as colunas, tipos de dado e quantos valores estão preenchidos.
# "Non-Null Count" mostra quantos valores NÃO estão vazios.
# Se "Non-Null Count" for menor que o total de linhas, há células em branco.
df.info()
df.describe(include="all")

# PERGUNTAS PARA OS ALUNOS:
# - Quantas linhas existem na base?
# - Quantas colunas existem?
# - Quais colunas possuem valores vazios?
# - Por que algumas reclamações não possuem data de fechamento?


# =============================================================================
# ETAPA 4 — Converter as colunas de data
# =============================================================================
# O Python lê datas como texto puro do CSV.
# Precisamos convertê-las para o tipo "datetime" (data de verdade)
# para podermos calcular diferenças entre datas (ex.: tempo de resolução).
#
# Nota: "data_fechamento" pode ter valores vazios (reclamações ainda abertas).
# pd.to_datetime() sabe lidar com isso e mantém o vazio como "NaT" (Not a Time).

df["data_abertura"] = pd.to_datetime(df["data_abertura"])
df["data_fechamento"] = pd.to_datetime(df["data_fechamento"])

df.info()


# =============================================================================
# ETAPA 5 — Criar a coluna: tempo de resolução em dias
# =============================================================================
# Subtraímos a data de fechamento da data de abertura.
# .dt.days converte o resultado (que seria "5 days") em um número inteiro (5).
# Para reclamações ainda abertas, o resultado será NaN (vazio), o que é correto.

df["tempo_resolucao_dias"] = (df["data_fechamento"] - df["data_abertura"]).dt.days

df[["id", "data_abertura", "data_fechamento", "tempo_resolucao_dias"]].head()


# =============================================================================
# ETAPA 6 — Calcular os indicadores principais
# =============================================================================
# Filtramos a tabela pelo status para contar cada categoria.
# Ex.: df[df["status"] == "Resolvida"] cria uma tabela temporária
# com apenas as linhas onde o status é "Resolvida".

total_reclamacoes = len(df)
total_resolvidas = len(df[df["status"] == "Resolvida"])
total_pendentes = len(df[df["status"] == "Pendente"])
total_em_andamento = len(df[df["status"] == "Em andamento"])

# .mean() ignora automaticamente os valores vazios no cálculo da média.
tempo_medio = df["tempo_resolucao_dias"].mean()
satisfacao_media = df["satisfacao"].mean()

print("Total de reclamações:", total_reclamacoes)
print("Total resolvidas:", total_resolvidas)
print("Total pendentes:", total_pendentes)
print("Total em andamento:", total_em_andamento)
print("Tempo médio de resolução:", round(tempo_medio, 2), "dias")
print("Satisfação média:", round(satisfacao_media, 2))


# =============================================================================
# ETAPA 7 — Gráfico: Reclamações por setor
# =============================================================================
# .value_counts() conta quantas reclamações cada setor recebeu.

reclamacoes_por_setor = df["setor"].value_counts()
reclamacoes_por_setor  # Exibe a contagem em forma de tabela

reclamacoes_por_setor.plot(kind="bar")
plt.title("Quantidade de reclamações por setor")
plt.xlabel("Setor")
plt.ylabel("Quantidade")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# ETAPA 8 — Gráfico: Reclamações por categoria
# =============================================================================
reclamacoes_por_categoria = df["categoria"].value_counts()
reclamacoes_por_categoria

reclamacoes_por_categoria.plot(kind="bar")
plt.title("Quantidade de reclamações por categoria")
plt.xlabel("Categoria")
plt.ylabel("Quantidade")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# ETAPA 9 — Gráfico de pizza: Distribuição por status
# =============================================================================
# Este gráfico mostra a proporção de reclamações em cada situação:
# Resolvida, Pendente ou Em andamento.

status = df["status"].value_counts()

status.plot(kind="pie", autopct="%1.1f%%")
plt.title("Distribuição das reclamações por status")
plt.ylabel("")
plt.show()


# =============================================================================
# ETAPA 10 — Gráfico: Reclamações por prioridade
# =============================================================================
prioridade = df["prioridade"].value_counts()

prioridade.plot(kind="bar")
plt.title("Quantidade de reclamações por prioridade")
plt.xlabel("Prioridade")
plt.ylabel("Quantidade")
plt.show()


# =============================================================================
# ETAPA 11 — Gráfico de linha: Evolução diária das reclamações
# =============================================================================
# Agrupamos por data de abertura e contamos quantas reclamações foram abertas
# em cada dia. O gráfico de linha mostra a variação ao longo do tempo.
#
# Usamos plt.plot() diretamente (em vez de .plot()) para evitar um problema
# de compatibilidade com índices de data no pandas mais recente.

reclamacoes_por_data = df.groupby("data_abertura").size()

plt.figure()
plt.plot(reclamacoes_por_data.index, reclamacoes_por_data.values, marker="o")
plt.title("Evolução diária das reclamações")
plt.xlabel("Data de abertura")
plt.ylabel("Quantidade de reclamações")
plt.xticks(rotation=45)
plt.tight_layout()  # Ajusta o espaçamento para os rótulos não serem cortados
plt.show()


# =============================================================================
# ETAPA 12 — Gráfico: Tempo médio de resolução por setor
# =============================================================================
# .groupby("setor") agrupa por setor e .mean() calcula a média do tempo
# de resolução de cada setor. Setores com média alta demoram mais para resolver.

tempo_por_setor = df.groupby("setor")["tempo_resolucao_dias"].mean().sort_values(ascending=False)

tempo_por_setor.plot(kind="bar")
plt.title("Tempo médio de resolução por setor")
plt.xlabel("Setor")
plt.ylabel("Tempo médio em dias")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# ETAPA 13 — Gráfico: Satisfação média por setor
# =============================================================================
# Aqui vemos qual setor deixou os alunos mais ou menos satisfeitos.
# .sort_values() sem argumento ordena do menor para o maior (crescente).

satisfacao_por_setor = df.groupby("setor")["satisfacao"].mean().sort_values()

satisfacao_por_setor.plot(kind="bar")
plt.title("Satisfação média por setor")
plt.xlabel("Setor")
plt.ylabel("Nota média de satisfação")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# DESAFIO EXTRA
# =============================================================================

# ── Listar reclamações pendentes, da mais antiga para a mais recente ──────────
# Filtramos apenas as reclamações com status "Pendente" e ordenamos
# pela data de abertura (as mais antigas primeiro, pois precisam de atenção).

pendentes = df[df["status"] == "Pendente"].sort_values("data_abertura")

pendentes[["id", "data_abertura", "setor", "categoria", "prioridade", "descricao"]]


# ── Verificar se cada reclamação foi resolvida em até 3 dias ─────────────────
# Criamos uma nova coluna com True/False:
#   True  = resolvida em até 3 dias (dentro do prazo)
#   False = demorou mais de 3 dias (ou ainda não foi resolvida)
# O operador "<=" significa "menor ou igual a".

df["resolvida_ate_3_dias"] = df["tempo_resolucao_dias"] <= 3

df[["id", "status", "tempo_resolucao_dias", "resolvida_ate_3_dias"]].head()
