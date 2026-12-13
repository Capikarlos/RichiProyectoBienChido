# DungeonBalance AI

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/Data_License-CC_BY_4.0-lightgrey?style=flat-square)

**Estimación de dificultad de encuentros de Dungeons & Dragons 5e mediante una red neuronal de dos ramas.**

Proyecto académico desarrollado en el **Instituto Politécnico Nacional (IPN) – UPIIT Campus Tlaxcala** para la unidad de aprendizaje *Redes Neuronales y Aprendizaje Profundo*.

---

## 1. Descripción del proyecto

DungeonBalance AI es una herramienta de regresión supervisada que estima la proporción de puntos de vida (PV) finales de un grupo de aventureros al concluir un combate de D&D 5e, a partir de 8 atributos agregados disponibles antes del inicio del encuentro:

- **Rama de aventureros (5 variables):** número de jugadores, PV máximos del grupo, PV iniciales del grupo, Clase de Armadura (CA) media y nivel medio.
- **Rama de monstruos (3 variables):** número de enemigos, PV máximos totales y CA media.

La etiqueta objetivo se define como:

$$y = \frac{\sum HP_{\text{final}}}{\sum HP_{\max,\text{inicial}}} \in [0, 1]$$

La dificultad aproximada se interpreta como $1 - y$. El modelo se entrenó sobre registros reales de partidas de Avrae/Discord provenientes del conjunto de datos **FIREBALL** (Zhu et al., ACL 2023), aplicando particiones agrupadas por canal y controlador para garantizar cero fuga de información entre entrenamiento, validación y prueba.

---

## 2. Resultados experimentales

Se extrajeron **1,500 encuentros válidos** a partir de 16,480 archivos originales. Tras la separación sin fuga (0 canales y 0 controladores compartidos), se conservaron **575 encuentros** divididos en entrenamiento (353), validación (70) y prueba (152).

Evaluación final en prueba sobre tres semillas (`42`, `123`, `2026`):

| Modelo | Parámetros | MAE (media ± DE) | RMSE (media ± DE) | $R^2$ (media ± DE) |
|---|---:|---:|---:|---:|
| Random Forest | — | 0.2400 ± 0.0020 | 0.3026 ± 0.0020 | -0.2106 ± 0.0156 |
| **Dos ramas (propuesto)** | **2,465** | **0.2400 ± 0.0100** | **0.2925 ± 0.0068** | **-0.1312 ± 0.0521** |
| MLP (una rama) | 2,689 | 0.2407 ± 0.0033 | 0.2920 ± 0.0038 | -0.1275 ± 0.0290 |
| Regresión lineal | — | 0.2540 ± 0.0000 | 0.3004 ± 0.0000 | -0.1928 ± 0.0000 |
| MLP sin monstruos (ablación) | 2,497 | 0.2797 ± 0.0023 | 0.3210 ± 0.0027 | -0.3626 ± 0.0225 |
| Media de entrenamiento | — | 0.3004 ± 0.0000 | 0.3320 ± 0.0000 | -0.4573 ± 0.0000 |

### Hallazgos clave
- **Hipótesis:** La red de dos ramas reduce el MAE relativo en **5.50 %** respecto a la regresión lineal (0.2400 frente a 0.2540), cumpliendo descriptivamente el umbral del 5 % en esta partición.
- **Ablación:** Eliminar las variables de monstruos incrementa el MAE en +0.0390 (de 0.2407 a 0.2797), confirmando que la información del bando enemigo aporta señal relevante.
- **Modelo en producción:** La aplicación web utiliza los pesos de la arquitectura de dos ramas con la semilla `123` (seleccionada en validación; MAE de prueba: 0.2293) junto con una guardia de soporte que exige al menos 5 casos comparables en entrenamiento.

---

## 3. Estructura del repositorio

```text
DungeonBalance-AI/
├── .streamlit/
│   └── config.toml                # Tema visual de la aplicación web
├── data/
│   ├── encuentros.csv             # Dataset tabular anonimizado y verificado (SHA-256)
│   └── extraccion.json            # Metadatos y auditoría de extracción
├── figures/                       # Gráficas experimentales (arquitectura, curvas, residuos, EDA)
├── models/
│   ├── dos_ramas.pt               # Pesos del modelo principal (semilla 123)
│   ├── scaler.joblib              # Escalador ajustado exclusivamente en entrenamiento
│   └── ...                        # Modelos de referencia para comparativa en vivo
├── results/                       # Tablas CSV de métricas, particiones, errores e índices
├── app.py                         # Interfaz web en Streamlit (4 pestañas)
├── inferencia.py                  # Arquitectura PyTorch, carga de artefactos y guardia de soporte
├── requirements.txt               # Dependencias compatibles con despliegue en la nube
├── .gitignore                     # Exclusiones de archivos temporales
└── README.md                      # Documentación del proyecto
```

---

## 4. Instalación y ejecución local

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/TU_USUARIO/TU_REPOSITORIO.git
   cd TU_REPOSITORIO
   ```

2. Crear un entorno virtual e instalar dependencias:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # En Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Iniciar la aplicación web:
   ```bash
   streamlit run app.py
   ```

---

## 5. Despliegue en Streamlit Community Cloud

1. Subir el repositorio a GitHub asegurando que incluya `app.py`, `inferencia.py`, `requirements.txt`, `.streamlit/config.toml` y las carpetas `data/`, `models/`, `results/` y `figures/`.
2. Ingresar a [share.streamlit.io](https://share.streamlit.io/) e iniciar sesión con la cuenta de GitHub.
3. Seleccionar **New app**, elegir el repositorio, la rama `main` y establecer `app.py` como archivo principal.
4. Presionar **Deploy**.

---

## 6. Datos, ética y limitaciones

- **Fuente y licencia:** Datos derivados de [FIREBALL](https://github.com/zhudotexe/FIREBALL) (Zhu et al., ACL 2023) bajo licencia **CC BY 4.0**. Todos los identificadores de combate, canal y jugadores están anonimizados y no se almacenan mensajes ni nombres personales.
- **Limitaciones:** El modelo únicamente procesa 8 estadísticas agregadas iniciales (no considera daño por turno, hechizos, resistencias, terreno ni decisiones tácticas). La predicción es exploratoria y no representa probabilidad de victoria, diversión ni riesgo exacto de TPK.

---

## 7. Créditos académicos

- **Institución:** Instituto Politécnico Nacional (IPN) – UPIIT Campus Tlaxcala
- **Asignatura:** Redes Neuronales y Aprendizaje Profundo
- **Docente:** Dr. Ricardo Ramos Aguilar
- **Integrantes:** [Completar nombres del equipo]