# 📈 Predictor de Ventas — Guía de instalación y uso

Sistema de predicción mensual de ventas con reentrenamiento automático.
Todo corre en local: sin servidores externos, sin cloud, sin suscripciones.

---

## ⚙️ Requisitos previos

- **Python 3.11 o superior**
  - Windows: https://www.python.org/downloads/
  - Mac: `brew install python` (o desde python.org)
  - Linux: `sudo apt install python3.11 python3.11-venv`

- **Git** (opcional, solo si clonas el repositorio)

---

## 🚀 Instalación paso a paso

### 1. Abre una terminal en la carpeta del proyecto

En Windows: haz clic derecho dentro de la carpeta `sales_predictor` → "Abrir en Terminal"  
En Mac/Linux: abre Terminal y navega con `cd ruta/a/sales_predictor`

### 2. Crea un entorno virtual (recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

Verás que el prompt cambia a `(venv)` — eso indica que está activo.

### 3. Instala las dependencias

```bash
pip install -r requirements.txt
```

La primera vez puede tardar 2-3 minutos. Solo se hace una vez.

### 4. Arranca la aplicación

```bash
streamlit run app.py
```

Se abrirá automáticamente tu navegador en `http://localhost:8501`.  
Si no se abre solo, copia esa URL y pégala en el navegador.

---

## 📁 Estructura del proyecto

```
sales_predictor/
│
├── app.py                    ← Aplicación principal (ejecutar esto)
├── requirements.txt          ← Dependencias Python
│
├── utils/
│   ├── data_pipeline.py      ← Carga, limpieza y feature engineering
│   └── charts.py             ← Todas las visualizaciones
│
├── models/
│   ├── ml_model.py           ← Lógica del modelo XGBoost
│   ├── modelo.pkl            ← Modelo entrenado (se genera al entrenar)
│   ├── scaler.pkl            ← Escalador de features (se genera al entrenar)
│   └── metadata.json         ← Métricas y metadatos (se genera al entrenar)
│
└── data/
    ├── ejemplo_ventas.csv    ← Datos de ejemplo para probar
    ├── historico.csv         ← Datos acumulados (se genera automáticamente)
    └── predicciones.csv      ← Historial de errores (se genera automáticamente)
```

---

## 📊 Formato de los CSV

### ventas.csv (obligatorio)

| fecha | ventas |
|-------|--------|
| 2022-01 | 320000 |
| 2022-02 | 295000 |

- `fecha`: formato `YYYY-MM`, `YYYY-MM-DD` o `DD/MM/YYYY`
- `ventas`: importe total del mes en euros (número sin puntos ni símbolo €)
- **Mínimo 12 meses** de histórico para que el modelo funcione bien

### hospitales.csv (opcional)

| fecha | hospital | n_visitas | zona |
|-------|----------|-----------|------|
| 2022-01 | H. Central | 4200 | Norte |

### competidores.csv (opcional)

| fecha | precio_competidor | cuota_mercado |
|-------|-------------------|---------------|
| 2022-01 | 125.5 | 0.32 |

---

## 🔄 Flujo de trabajo mensual

```
MES NUEVO
    │
    ▼
[Predicción]  →  El modelo calcula las ventas esperadas del próximo mes
    │
    ▼
[Esperar]     →  Transcurre el mes
    │
    ▼
[Registrar]   →  Introduces la venta real obtenida
    │
    ▼
[Reentrenar]  →  El sistema aprende del error automáticamente
    │
    ▼
  REPITE  ──────────────────────────────────────────────────────────┐
                                                                    │
                                              El modelo mejora cada mes
```

---

## 🧠 Cómo aprende el modelo

El modelo usa **XGBoost** (gradient boosting), uno de los algoritmos más potentes para series temporales tabulares. Las variables que usa automáticamente son:

- **Lags temporales**: ventas de los 1, 2, 3, 6 y 12 meses anteriores
- **Medias móviles**: media de los últimos 3, 6 y 12 meses
- **Volatilidad**: desviación estándar reciente
- **Estacionalidad**: mes del año, trimestre (con transformación seno/coseno)
- **Festivos**: número de festivos nacionales en el mes
- **Tendencia**: dirección general de crecimiento o caída
- **Variables externas**: datos de hospitales, precios de competidores

Cada vez que introduces una venta real, el modelo se reentrena con **todos** los datos acumulados (no solo el último mes), lo que le permite aprender patrones a largo plazo y corregir sesgos sistemáticos.

---

## ❓ Preguntas frecuentes

**¿Los datos salen de mi ordenador?**  
No. Todo funciona localmente. Ningún dato se envía a internet.

**¿Qué pasa si cierro la app?**  
Los datos y el modelo quedan guardados en los ficheros de la carpeta `data/` y `models/`. Al volver a abrir la app, todo estará como lo dejaste.

**¿Puedo usar la app en otro ordenador?**  
Sí. Copia toda la carpeta `sales_predictor/` al otro ordenador y sigue los pasos de instalación. Los datos y el modelo viajan con la carpeta.

**¿Cuántos meses necesito para empezar?**  
Mínimo 12 meses, pero con 24+ meses la precisión mejora significativamente. Con 36 meses (3 años) el modelo captura bien la estacionalidad anual.

**¿El modelo mejora con el tiempo?**  
Sí, eso es precisamente el objetivo. Cada mes añade un punto de dato real, el modelo aprende de sus errores y las predicciones futuras son más precisas.

---

## 🛠️ Solución de problemas

**"No se reconoce streamlit"** → El entorno virtual no está activado. Ejecuta primero `venv\Scripts\activate` (Windows) o `source venv/bin/activate` (Mac/Linux).

**"ModuleNotFoundError"** → Ejecuta `pip install -r requirements.txt` de nuevo.

**El navegador no se abre solo** → Copia `http://localhost:8501` y pégalo en tu navegador.

**La app va lenta al entrenar** → Normal la primera vez. XGBoost con 300 estimadores puede tardar 10-30 segundos según el equipo.
