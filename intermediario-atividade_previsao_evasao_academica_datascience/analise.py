# =============================================================================
# ATIVIDADE INTERMEDIÁRIA DE DATA SCIENCE: PREVISÃO DE EVASÃO ACADÊMICA
# Faculdade Tech ABC
# =============================================================================
#
# CONTEXTO:
#   Evasão acadêmica é quando um aluno abandona o curso antes de se formar.
#   Nesta atividade, usamos Machine Learning (aprendizado de máquina) para
#   criar um modelo que prevê quais alunos têm maior risco de evasão.
#
# O QUE É MACHINE LEARNING?
#   É uma área da Inteligência Artificial onde o computador aprende padrões
#   a partir de exemplos (dados históricos). Aqui, o modelo vai aprender
#   com dados de alunos que evadiram ou não, e usará isso para prever
#   situações futuras.
#
# ATENÇÃO ÉTICA:
#   O modelo é uma ferramenta de apoio, não de punição.
#   Deve ser usado para oferecer ajuda aos alunos em risco, não para
#   prejudicá-los ou excluí-los.
#
# BIBLIOTECAS USADAS:
#   - pandas: para ler e manipular tabelas
#   - matplotlib: para criar gráficos
#   - sklearn (scikit-learn): biblioteca de Machine Learning
# =============================================================================

import pandas as pd
import matplotlib.pyplot as plt

# Importações do scikit-learn (biblioteca de Machine Learning):
# - train_test_split: divide os dados em treino e teste
# - DecisionTreeClassifier: modelo de Árvore de Decisão
# - RandomForestClassifier: modelo de Floresta Aleatória (conjunto de árvores)
# - accuracy_score: calcula a acurácia (% de acertos do modelo)
# - confusion_matrix: tabela de acertos e erros por classe
# - classification_report: relatório completo com precisão, recall e F1
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# =============================================================================
# ETAPA 2 — Carregar a base de dados
# =============================================================================
df = pd.read_csv("evasao_academica.csv")

df.head()


# =============================================================================
# ETAPA 3 — Conhecer a base
# =============================================================================
# Identificamos quantos alunos, quais colunas e se há valores ausentes.
df.info()
df.describe(include="all")

# PERGUNTAS PARA OS ALUNOS:
# - Quantos alunos existem na base?
# - Qual é a variável-alvo? (a coluna que queremos prever)
# - Quais variáveis são numéricas?
# - Quais variáveis são categóricas (texto)?
# - A base possui valores ausentes?


# =============================================================================
# ETAPA 4 — Analisar a distribuição da evasão
# =============================================================================
# Antes de treinar o modelo, é importante saber quantos alunos evadiram
# e quantos não evadiram. Se uma classe for muito maior que a outra,
# dizemos que os dados estão "desbalanceados", o que pode afetar o modelo.

df["evasao"].value_counts()

df["evasao"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Distribuição da evasão acadêmica")
plt.ylabel("")
plt.show()


# =============================================================================
# ETAPA 5 — Comparar médias: alunos evadidos x não evadidos
# =============================================================================
# Agrupamos por "evasao" (Sim/Não) e calculamos a média de cada variável
# numérica. Isso nos ajuda a identificar quais fatores diferem entre
# os dois grupos — e quais podem ser bons indicadores de risco.

df.groupby("evasao")[[
    "media_notas",
    "frequencia_percentual",
    "disciplinas_reprovadas",
    "acessos_ava_mes",
    "atividades_entregues_percentual",
    "atraso_financeiro_dias",
    "distancia_km",
    "satisfacao_curso"
]].mean()


# =============================================================================
# ETAPA 6 — Gráfico: Frequência média por grupo de evasão
# =============================================================================
df.groupby("evasao")["frequencia_percentual"].mean().plot(kind="bar")
plt.title("Frequência média por situação de evasão")
plt.xlabel("Evasão")
plt.ylabel("Frequência média (%)")
plt.xticks(rotation=0)
plt.show()


# =============================================================================
# ETAPA 7 — Gráfico: Nota média por grupo de evasão
# =============================================================================
df.groupby("evasao")["media_notas"].mean().plot(kind="bar")
plt.title("Média de notas por situação de evasão")
plt.xlabel("Evasão")
plt.ylabel("Média de notas")
plt.xticks(rotation=0)
plt.show()


# =============================================================================
# ETAPA 8 — Gráfico: Atraso financeiro por grupo de evasão
# =============================================================================
df.groupby("evasao")["atraso_financeiro_dias"].mean().plot(kind="bar")
plt.title("Atraso financeiro médio por situação de evasão")
plt.xlabel("Evasão")
plt.ylabel("Dias de atraso")
plt.xticks(rotation=0)
plt.show()


# =============================================================================
# ETAPA 9 — Separar variáveis de entrada (X) e saída (y)
# =============================================================================
# Em Machine Learning, chamamos de:
#   X = variáveis de entrada / preditoras (o que o modelo vai "ler")
#   y = variável-alvo / saída (o que o modelo deve prever)
#
# Removemos "id_aluno" porque é só um número de identificação, sem valor preditivo.
# Removemos "evasao" de X porque ela é exatamente o que queremos prever (é o y).

X = df.drop(columns=["id_aluno", "evasao"])
y = df["evasao"]

X.head()


# =============================================================================
# ETAPA 10 — Converter variáveis categóricas com One-Hot Encoding
# =============================================================================
# Modelos de Machine Learning trabalham apenas com números.
# Colunas com texto como "Sim"/"Não" ou "ADS"/"CC"/"SI" precisam ser
# transformadas em colunas numéricas (0 e 1).
#
# Exemplo: a coluna "turno" com valores "Manhã"/"Noite" vira:
#   turno_Noite = 1 se for Noite, 0 se for Manhã
#
# drop_first=True evita redundância (se turno_Noite=0, já sabemos que é Manhã).

X = pd.get_dummies(X, drop_first=True)

X.head()


# =============================================================================
# ETAPA 11 — Dividir os dados em treino e teste
# =============================================================================
# Dividimos os dados em dois conjuntos:
#   - Treino (75%): usado para o modelo aprender os padrões
#   - Teste  (25%): usado para avaliar se o modelo aprendeu bem com dados novos
#
# É como estudar com uma apostila (treino) e depois fazer uma prova (teste).
#
# test_size=0.25 → 25% para teste
# random_state=42 → garante que a divisão seja a mesma toda vez que rodarmos
# stratify=y → garante que a proporção de Sim/Não seja igual nos dois conjuntos

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Tamanho do treino:", X_train.shape)  # (linhas, colunas)
print("Tamanho do teste:", X_test.shape)


# =============================================================================
# ETAPA 12 — Treinar o modelo: Árvore de Decisão
# =============================================================================
# Uma Árvore de Decisão funciona como um fluxograma de perguntas:
# "A frequência é menor que 65%? Se sim, vá para a esquerda. Se não, direita."
# max_depth=4 limita a profundidade máxima da árvore (evita overfitting*).
#
# *Overfitting = quando o modelo decora os dados de treino mas erra nos novos.

modelo_arvore = DecisionTreeClassifier(max_depth=4, random_state=42)

# .fit() é o comando que faz o modelo "aprender" a partir dos dados de treino.
modelo_arvore.fit(X_train, y_train)

# .predict() usa o que aprendeu para prever a evasão nos dados de teste.
previsoes_arvore = modelo_arvore.predict(X_test)


# =============================================================================
# ETAPA 13 — Avaliar a Árvore de Decisão
# =============================================================================
# accuracy_score = proporção total de acertos (ex.: 0.87 = 87% de acertos)
print("Acurácia:", accuracy_score(y_test, previsoes_arvore))

# Matriz de confusão: tabela com acertos e erros por classe.
# Linhas = valores reais. Colunas = valores previstos pelo modelo.
# Exemplo de leitura:
#   [[9, 0],   → 9 "Não" previstos corretamente, 0 "Não" previstos errado
#    [2, 4]]   → 2 "Sim" previstos como "Não" (erro!), 4 "Sim" corretos
print("\nMatriz de confusão:")
print(confusion_matrix(y_test, previsoes_arvore))

# Relatório completo com as principais métricas:
#   - Precisão: dos alunos previstos como evasão, quantos realmente evadiram?
#   - Recall:   dos alunos que realmente evadiram, quantos o modelo encontrou?
#   - F1-score: média harmônica entre precisão e recall (equilíbrio entre os dois)
print("\nRelatório de classificação:")
print(classification_report(y_test, previsoes_arvore))


# =============================================================================
# ETAPA 14 — Treinar o modelo: Random Forest (Floresta Aleatória)
# =============================================================================
# O Random Forest cria várias Árvores de Decisão e combina os resultados.
# É como uma "votação" entre muitas árvores — mais robusto que uma única árvore.
#
# n_estimators=100 → cria 100 árvores diferentes
# max_depth=5 → cada árvore pode ter no máximo 5 níveis de profundidade

modelo_rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

modelo_rf.fit(X_train, y_train)

previsoes_rf = modelo_rf.predict(X_test)


# =============================================================================
# ETAPA 15 — Avaliar o Random Forest
# =============================================================================
print("Acurácia:", accuracy_score(y_test, previsoes_rf))

print("\nMatriz de confusão:")
print(confusion_matrix(y_test, previsoes_rf))

print("\nRelatório de classificação:")
print(classification_report(y_test, previsoes_rf))


# =============================================================================
# ETAPA 16 — Importância das variáveis
# =============================================================================
# O Random Forest calcula qual variável mais influenciou nas decisões do modelo.
# Variáveis com maior importância são os melhores indicadores de evasão.
# Isso é útil para saber em quais fatores a instituição deve focar.

importancias = pd.Series(
    modelo_rf.feature_importances_,  # array com o peso de cada variável
    index=X.columns                  # nomes das variáveis como índice
).sort_values(ascending=False)

importancias.head(10)  # Mostra as 10 mais importantes

importancias.head(10).plot(kind="bar")
plt.title("Top 10 variáveis mais importantes para o modelo")
plt.xlabel("Variável")
plt.ylabel("Importância")
plt.xticks(rotation=45)
plt.show()


# =============================================================================
# ETAPA 17 — Simular previsão para um novo aluno
# =============================================================================
# Criamos um dicionário com as características de um aluno fictício
# e pedimos ao modelo para prever se ele está em risco de evasão.
#
# Atenção: as colunas devem ter exatamente os mesmos nomes que foram
# gerados pelo get_dummies() na etapa 10 (com sufixos como "_Sim", "_Noite").

novo_aluno = {
    "periodo": 2,
    "idade": 24,
    "media_notas": 5.9,
    "frequencia_percentual": 62,
    "disciplinas_reprovadas": 3,
    "acessos_ava_mes": 7,
    "atividades_entregues_percentual": 45,
    "atraso_financeiro_dias": 40,
    "distancia_km": 20.0,
    "satisfacao_curso": 2,
    "curso_CC": 0,       # 0 = não é CC
    "curso_SI": 0,       # 0 = não é SI (portanto é ADS, a categoria de referência)
    "turno_Noite": 1,    # 1 = turno da noite
    "bolsista_Sim": 0,   # 0 = não é bolsista
    "trabalha_Sim": 1,   # 1 = trabalha
    "participa_monitoria_Sim": 0  # 0 = não participa de monitoria
}

# Transformamos o dicionário em uma tabela de 1 linha.
novo_aluno_df = pd.DataFrame([novo_aluno])

# .reindex() garante que as colunas fiquem na mesma ordem do treino.
# fill_value=0 preenche com 0 qualquer coluna que esteja faltando.
novo_aluno_df = novo_aluno_df.reindex(columns=X.columns, fill_value=0)

# .predict() retorna "Sim" ou "Não" — a previsão do modelo.
modelo_rf.predict(novo_aluno_df)


# =============================================================================
# ETAPA 18 — Ver a probabilidade de evasão
# =============================================================================
# .predict_proba() retorna a probabilidade estimada para cada classe.
# Ex.: [0.25, 0.75] → 25% de chance de "Não" e 75% de chance de "Sim".
# Isso é mais informativo que apenas "Sim" ou "Não".

modelo_rf.predict_proba(novo_aluno_df)

# Para saber qual coluna é "Sim" e qual é "Não":
modelo_rf.classes_


# =============================================================================
# DESAFIO EXTRA
# =============================================================================

# ── Regressão Logística (terceiro modelo para comparar) ───────────────────────
# A Regressão Logística é um modelo estatístico clássico para classificação.
# Pipeline encadeia duas etapas: primeiro normaliza os dados (StandardScaler),
# depois aplica o modelo. A normalização é necessária porque a Regressão
# Logística é sensível à escala dos dados (ex.: nota 0–10 vs. frequência 0–100).

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

modelo_logistico = Pipeline([
    ("scaler", StandardScaler()),       # Normaliza os dados (coloca na mesma escala)
    ("modelo", LogisticRegression(max_iter=1000))  # O modelo em si
])

modelo_logistico.fit(X_train, y_train)

previsoes_logistico = modelo_logistico.predict(X_test)

print("Acurácia:", accuracy_score(y_test, previsoes_logistico))
print(confusion_matrix(y_test, previsoes_logistico))
print(classification_report(y_test, previsoes_logistico))


# ── Lista dos alunos com maior probabilidade de evasão ───────────────────────
# Usamos o modelo para calcular a probabilidade de evasão de TODOS os alunos
# da base e listamos os 10 com maior risco.

# .predict_proba(X) calcula as probabilidades para todos os alunos.
probabilidades = modelo_rf.predict_proba(X)

# Encontramos qual coluna corresponde à classe "Sim" (evasão = sim).
indice_classe_sim = list(modelo_rf.classes_).index("Sim")

# Adicionamos a probabilidade de evasão como nova coluna na tabela.
df["probabilidade_evasao"] = probabilidades[:, indice_classe_sim]

alunos_maior_risco = df.sort_values("probabilidade_evasao", ascending=False).head(10)

alunos_maior_risco[[
    "id_aluno", "curso", "periodo",
    "media_notas", "frequencia_percentual", "disciplinas_reprovadas",
    "acessos_ava_mes", "atraso_financeiro_dias", "satisfacao_curso",
    "probabilidade_evasao"
]]


# ── Classificar o nível de risco de cada aluno ───────────────────────────────
# Criamos categorias de risco com base na probabilidade estimada pelo modelo.

def classificar_risco(prob):
    if prob >= 0.70:
        return "Alto"    # Atenção urgente
    elif prob >= 0.40:
        return "Médio"   # Monitorar de perto
    else:
        return "Baixo"   # Situação estável

df["nivel_risco"] = df["probabilidade_evasao"].apply(classificar_risco)

df[["id_aluno", "curso", "probabilidade_evasao", "nivel_risco"]].head()
