# IMPORTAÇÕES E ETAPA 1: CARREGAMENTO DOS DADOS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv("AI_Developer_Performance_Extended_1000.csv")

print("--- Informações Iniciais ---")
print(df.info())
print("\n--- Primeiras Linhas ---")
print(df.head())

# ETAPA 2: LIMPEZA E PRÉ-PROCESSAMENTO

TARGET_COLUMN = 'Task_Success_Rate'

X = df.drop(TARGET_COLUMN, axis=1)  # Features
y = df[TARGET_COLUMN]  # Target

print(f"\nVariável Alvo: {TARGET_COLUMN}")
print(f"Número de Features (X): {X.shape[1]}")

# ETAPA 3: ANÁLISE EXPLORATÓRIA DOS DADOS

correlation_matrix = df.corr()
plt.figure(figsize=(12, 10))
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt=".2f",
    linewidths=.5,
    cbar_kws={'label': 'Coeficiente de Correlação'}
)
plt.title('Mapa de Calor de Correlação entre Todas as Variáveis', fontsize=16)
plt.yticks(rotation=0)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

print("\n--- Correlação com o Target (Task_Success_Rate) ---")
print(correlation_matrix[TARGET_COLUMN].sort_values(ascending=False))

# ETAPA 4: DIVISÃO E PADRONIZAÇÃO DOS DADOS

TEST_SIZE = 0.2
RANDOM_STATE = 42

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

numerical_cols = X_train.columns

scaler = StandardScaler()

X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

print(f"Shape de X de Treino: {X_train.shape}")
print(f"Shape de X de Teste: {X_test.shape}")
print("\n--- Padronização Concluída (Head de X_train) ---")
print(X_train.head().to_markdown(numalign="left", stralign="left"))

# ETAPA 5: TREINAMENTO E AVALIAÇÃO DOS MODELOS DE REGRESSÃO

models = {
    "Regressão Linear": LinearRegression(),
    "Árvore de Decisão": DecisionTreeRegressor(max_depth=5, random_state=42),
    "SVR (SVM Regressor)": SVR(kernel='rbf'),
    "MLP Regressor": MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, solver='adam', random_state=42, early_stopping=True)
}

results_list = []

for name, model in models.items():
    print(f"\n--- Treinando {name} ---")

    # 1. Treinamento
    model.fit(X_train, y_train)

    # 2. Previsão
    y_pred = model.predict(X_test)

    # 3. Avaliação das Métricas
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    results_list.append({
        'Modelo': name,
        'R2 (R-quadrado)': r2,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse
    })

    print(f"R² (R-quadrado): {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")

results_regression = pd.DataFrame(results_list)

# ETAPA 6: COMPARAÇÃO DE RESULTADOS

print("\n--- Comparação de Desempenho dos Modelos (Métricas de Regressão) ---")
print(results_regression.sort_values(by='R2 (R-quadrado)',
      ascending=False).to_markdown(index=False, numalign="left", stralign="left"))

plt.figure(figsize=(10, 6))
sns.barplot(
    x='Modelo',
    y='R2 (R-quadrado)',
    data=results_regression.sort_values(by='R2 (R-quadrado)', ascending=False),
    palette='magma'
)

plt.title('Comparação do R-quadrado dos Modelos de Regressão', fontsize=16)
plt.xlabel('Modelo', fontsize=12)
plt.ylabel('R² (R-quadrado)', fontsize=12)
plt.axhline(0.75, color='red', linestyle='--', linewidth=1.5,
            label='Requisito Mínimo (R²=0.75)')
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend()
plt.tight_layout()
plt.show()
