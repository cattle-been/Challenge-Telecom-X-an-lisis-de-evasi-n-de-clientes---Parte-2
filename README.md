# 🤖 TelecomX_ML.ipynb — Modelos Predictivos de Churn

> Notebook de Machine Learning para predecir la evasión de clientes (Churn) en TelecomX LATAM. Utiliza el dataset limpio generado por `TelecomX_LATAM_vff.ipynb` para entrenar y comparar modelos de clasificación supervisada.

---

## 📋 Descripción

Este notebook es la **segunda etapa** del proyecto de análisis de churn de TelecomX. A partir del dataset preprocesado `TelecomX_clean.csv`, se construyen dos modelos predictivos — **Regresión Logística** y **Random Forest** — capaces de identificar qué clientes tienen mayor probabilidad de abandonar la empresa, habilitando acciones de retención anticipadas y personalizadas.

---

## 📁 Archivos Relacionados

```
TelecomX_LATAM/
│
├── TelecomX_LATAM_vff.ipynb       # Etapa 1: ETL + EDA (prerequisito)
├── TelecomX_clean.csv         # Dataset limpio de entrada ← generado en Etapa 1
├── TelecomX_Reto2.ipynb          # Etapa 2: Modelos predictivos ← este notebook
├── TelecomX_Data.json         # Dataset original
├── TelecomX_diccionario.md    # Diccionario de variables
└── README.md               # Este archivo
```

> ⚠️ **Prerequisito:** ejecutar primero `TelecomX_LATAM_vff.ipynb` para generar `TelecomX_clean.csv`.

---

## ⚙️ Requisitos

```bash
Python >= 3.8

# Librerías necesarias
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn      # para SMOTE
```

Instalación rápida:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

---

## 🚀 Cómo Ejecutar

### En Google Colab (recomendado)

1. Abre [Google Colab](https://colab.research.google.com/) y sube `TelecomX_Reto2.ipynb`.
2. Sube el archivo de datos limpio:

```python
from google.colab import files
files.upload()  # Selecciona TelecomX_clean.csv
```

3. Ejecuta todas las celdas en orden: `Runtime > Run all`.

### En local (Jupyter Notebook)

```bash
cd TelecomX_LATAM/
jupyter notebook TelecomX_Reto2.ipynb
```

Asegúrate de que `TelecomX_clean.csv` esté en el mismo directorio que el notebook.

---

## 🔧 Pipeline del Notebook

```
📌 PREPARACIÓN DE DATOS
  └── Carga de TelecomX_clean.csv
  └── Selección de features y variable objetivo (Churn_num)
  └── Encoding de variables categóricas (OneHotEncoder)
  └── División train/test (80% / 20%, estratificada)
  └── Balanceo de clases con SMOTE (solo sobre train)
  └── Escalado de variables numéricas (StandardScaler)

⚙️ ENTRENAMIENTO DE MODELOS
  └── Logistic Regression    (modelo baseline interpretable)
  └── Random Forest          (modelo ensemble por bagging)

📊 EVALUACIÓN Y COMPARACIÓN
  └── Métricas: Accuracy, Precision, Recall, F1-Score, ROC-AUC
  └── Matriz de confusión por modelo
  └── Curvas ROC comparativas
  └── Importancia de variables (Feature Importance — Random Forest)
  └── Coeficientes de impacto (Logistic Regression)

📄 INFORME FINAL
  └── Tabla comparativa de modelos
  └── Selección del mejor modelo
  └── Conclusiones y recomendaciones para producción
```

---

## 🎯 Variable Objetivo

| Variable | Tipo | Valores |
|----------|------|---------|
| `Churn_num` | Binaria | `1` = Cliente evadido · `0` = Cliente retenido |

**Distribución de clases:** ~74% No churn / ~26% Churn → desbalanceada.
Se aplica **SMOTE** sobre el conjunto de entrenamiento para equilibrar las clases antes del ajuste.

---

## 📊 Modelos Implementados

### 🔵 Regresión Logística
- Modelo lineal y altamente interpretable.
- Sirve como **baseline** para comparar el rendimiento del modelo más complejo.
- Permite analizar el peso de cada variable a través de sus coeficientes.
- Ideal para comunicar resultados al área de negocio.

### 🟢 Random Forest
- Modelo de ensamble basado en múltiples árboles de decisión (Bagging).
- Robusto frente a outliers y variables de distinta escala.
- Proporciona **importancia de variables** para interpretabilidad.
- Generalmente supera a modelos lineales en datasets con relaciones no lineales.

---

## 📈 Métricas de Evaluación

Dado el desbalance de clases (~74/26%), se prioriza **Recall** y **F1-Score** sobre Accuracy:

| Métrica | Descripción | Relevancia |
|---------|-------------|------------|
| **Recall** | % de churners detectados correctamente | 🔴 Alta — minimiza clientes que se van sin detectar |
| **Precision** | % de alertas que son churners reales | 🟠 Media — evita campañas de retención innecesarias |
| **F1-Score** | Balance entre Precision y Recall | 🔴 Alta — métrica principal de comparación |
| **ROC-AUC** | Capacidad discriminativa general | 🟠 Media — comparación global entre modelos |
| **Accuracy** | % de predicciones correctas totales | 🟡 Referencial — poco informativa con desbalance |

---

## 💡 Features con Mayor Poder Predictivo

Según los hallazgos del EDA (`TelecomX_Reto2.ipynb`), se espera que estas variables sean las más relevantes para los modelos:

| Variable | Impacto esperado en Churn |
|----------|--------------------------|
| `Contract` | Contratos mes a mes → mayor riesgo |
| `tenure` | Baja antigüedad → mayor riesgo |
| `InternetService` | Fibra óptica → mayor riesgo |
| `Charges.Monthly` | Cargos altos → mayor riesgo |
| `PaymentMethod` | Cheque electrónico → mayor riesgo |
| `num_addons` | Pocos servicios adicionales → mayor riesgo |

---

## 🔗 Conexión con el Proyecto

```
TelecomX_LATAM_vff.ipynb              TelecomX_Reto2.ipynb
──────────────────────            ────────────────────────────
 ETL + Limpieza de datos    →      Entrenamiento de modelos
 Análisis exploratorio      →      Validación con métricas
 TelecomX_clean.csv         →      Dataset de entrada
 Segmentos de riesgo        →      Scores de probabilidad de churn
```

---


*Este notebook es la continuación directa de `TelecomX_LATAM.ipynb`. Ambos conforman el pipeline integral de análisis y predicción de churn de TelecomX.*
