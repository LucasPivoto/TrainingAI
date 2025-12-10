import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==============================================================================
# ETAPA 1: CARREGAMENTO DOS DADOS
# ==============================================================================
df = pd.read_csv("fast_food_ordering_dataset.csv")

print("--- Informações Iniciais ---")
print(df.info())
print("\n--- Primeiras Linhas ---")
print(df.head())

# ==============================================================================
# ETAPA 2: LIMPEZA E PRÉ-PROCESSAMENTO
# ==============================================================================

LATE_THRESHOLD_MINUTES = 35
df['is_late'] = np.where(df['delivery_time_minutes']
                         >= LATE_THRESHOLD_MINUTES, 1, 0)

print("\n--- Distribuição da Variável-Alvo (is_late) ---")
print(df['is_late'].value_counts())

df['order_time'] = pd.to_datetime(df['order_time'])
df['order_hour'] = df['order_time'].dt.hour
df['order_dayofweek'] = df['order_time'].dt.dayofweek
df = df.drop('order_time', axis=1)

df = df.drop(['order_id', 'delivery_time_minutes'], axis=1)

categorical_cols = ['city', 'cuisine_type', 'payment_method']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\n--- Formato Final do Dataset para Modelagem (Head) ---")
print(df_encoded.head().to_markdown(
    index=False, numalign="left", stralign="left"))

X = df_encoded.drop('is_late', axis=1)
y = df_encoded['is_late']

# ==============================================================================
# ETAPA 3: ANÁLISE EXPLORATÓRIA DOS DADOS
# ==============================================================================

sns.set_style("whitegrid")

late_rate_by_hour = df_encoded.groupby('order_hour')['is_late'].mean() * 100

plt.figure(figsize=(10, 6))
sns.barplot(x=late_rate_by_hour.index,
            y=late_rate_by_hour.values, color='skyblue')

plt.title('Taxa de Pedidos Atrasados por Hora do Dia', fontsize=16)
plt.xlabel('Hora do Pedido (0 a 23)', fontsize=12)
plt.ylabel('Taxa de Atraso (%)', fontsize=12)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# ==============================================================================
# ETAPA 4: DIVISÃO ENTRE TREINO E TESTE
# ==============================================================================
TEST_SIZE = 0.2
RANDOM_STATE = 42

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"Shape de X de Treino: {X_train.shape}")
print(f"Shape de X de Teste: {X_test.shape}")


# ==============================================================================
# ETAPA 5 - PRÉ-PROCESSAMENTO FINAL: PADRONIZAÇÃO
# ==============================================================================

numerical_cols = ['order_value', 'items_count',
                  'order_hour', 'order_dayofweek']
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

print("\n--- Padronização Concluída ---")

# ==============================================================================
# ETAPA 6: TREINAMENTO E AVALIAÇÃO DOS MODELOS
# ==============================================================================

models = {
    "Regressão Logística": LogisticRegression(random_state=42, solver='liblinear'),
    "Árvore de Decisão": DecisionTreeClassifier(max_depth=5, random_state=42),
    "SVM": SVC(kernel='rbf', random_state=42),
    "MLP (Rede Neural)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, solver='adam', random_state=42, early_stopping=True)
}

results_list = []

for name, model in models.items():
    print(f"\n--- Treinando {name} ---")

    # Treinamento
    model.fit(X_train, y_train)

    # Previsão
    y_pred = model.predict(X_test)

    # Avaliação
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred)

    results_list.append({
        'Modelo': name,
        'Acurácia': accuracy,
        'Precisão': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Matriz de Confusão': conf_matrix
    })

    print(f"Acurácia: {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("Matriz de Confusão:")
    print(conf_matrix)

results_classification = pd.DataFrame(results_list)

# ==============================================================================
# ETAPA 7: COMPARAÇÃO DE RESULTADOS
# ==============================================================================

print("\n--- Comparação de Desempenho dos Modelos (Métricas Principais) ---")
display_cols = ['Modelo', 'Acurácia', 'Precisão', 'Recall', 'F1-Score']
print(results_classification[display_cols].sort_values(
    by='Acurácia', ascending=False).to_markdown(index=False, numalign="left", stralign="left"))

plt.figure(figsize=(10, 6))
sns.barplot(
    x='Modelo',
    y='Acurácia',
    data=results_classification.sort_values(by='Acurácia', ascending=False),
    palette='viridis'
)
plt.title('Comparação da Acurácia dos Modelos de Classificação', fontsize=16)
plt.xlabel('Modelo', fontsize=12)
plt.ylabel('Acurácia (Score)', fontsize=12)
plt.ylim(0.5, 1.0)
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

print("\n--- Processo de Classificação Concluído ---")
