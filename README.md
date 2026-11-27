# Prediccion de suscripcion a un deposito bancario

Proyecto guiado de Machine Learning supervisado: descarga de datos publicos, exploracion, limpieza, preparacion, comparacion de modelos y evaluacion en datos no vistos.

## El problema y su utilidad

Una entidad bancaria quiere estimar que clientes pueden suscribirse a un deposito a plazo tras una llamada de marketing. El modelo puede ayudar a priorizar contactos, pero no sustituye la decision del cliente ni debe usarse como unica base para excluir personas.

- **Tipo de problema:** clasificacion binaria (`y`: no/si).
- **Fuente:** [UCI Machine Learning Repository - Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing).
- **Tamano original:** 45.211 observaciones y 17 columnas, superior al minimo de 1.000 filas x 10 columnas de la consigna.
- **Objetivo de modelado:** ordenar prospectos segun la probabilidad estimada de suscripcion.
- **Metrica principal:** average precision (area bajo la curva precision-recall), elegida porque la clase positiva es minoritaria. Tambien se reportan precision, recall, F1, ROC AUC, accuracy y balanced accuracy.
- **Alcance:** ejemplo didactico con datos publicos; los resultados no demuestran causalidad ni garantizan rendimiento en una campana futura.

## Guia paso a paso

Para instrucciones detalladas de instalacion en Windows, notebooks, solucion de problemas e interpretacion de resultados, consulta la [guia de ejecucion](./docs/guia_ejecucion.md).

### 1. Preparar el entorno

Instala Python 3.10 o posterior. Abre una terminal en la carpeta del proyecto y ejecuta:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell bloquea la activacion del entorno, ejecuta los comandos usando `.\.venv\Scripts\python.exe` en vez de activar el entorno.

### 2. Obtener y comprobar los datos originales

```powershell
python -m src.data_processing
```

El programa descarga desde UCI el archivo ZIP oficial solo si aun no existe la copia local, conserva el ZIP y el CSV originales en `data/raw/` y comprueba el numero minimo de filas, columnas y la variable objetivo. Hace falta conexion a internet solo para la primera descarga.

El archivo de origen es `bank-full.csv` (separado por punto y coma). La columna `y` indica si la persona suscribio el deposito. No modifiques los datos originales: las transformaciones se guardan por separado.

### 3. Limpiar y explorar

En `notebooks/02_LimpiezaEDA.ipynb` se revisan las dimensiones, tipos, estadisticos, valores ausentes y distribucion de la variable objetivo. La misma limpieza se puede ejecutar desde la terminal con:

```powershell
python -c "from src.data_processing import process_data; process_data()"
```

La preparacion elimina duplicados exactos, convierte `y` a 0/1 y transforma `pdays = -1` (sin contacto previo) en un indicador `previously_contacted`; el valor -1 restante pasa a ausente. La columna `duration` se excluye porque solo se conoce al terminar la llamada y filtraria la respuesta. Los valores `unknown` se conservan como categoria: no se asume que significan ausencia de dato. El resultado queda en `data/processed/`.

### 4. Separar entrenamiento y prueba

La etapa de entrenamiento crea una division estratificada reproducible (80% entrenamiento, 20% prueba) y guarda ambos conjuntos en `data/train/` y `data/test/`. El conjunto de prueba se reserva hasta la evaluacion final.

La imputacion de valores ausentes, el escalado numerico y la codificacion categorica forman parte de un `Pipeline` de scikit-learn y se ajustan dentro de cada particion de validacion. Asi se evita que informacion del test o de los folds de validacion se filtre al preprocesamiento.

### 5. Comparar y afinar modelos

```powershell
python -m src.training
```

Se comparan cinco modelos supervisados distintos: regresion logistica, arbol de decision, Random Forest, Extra Trees e HistGradientBoosting. Un clasificador Dummy aporta una referencia sencilla. `GridSearchCV` evalua las alternativas con validacion cruzada estratificada de 3 folds y average precision; el mejor pipeline se guarda como `models/final_model.joblib`. Se guardan tambien los cinco modelos y las tablas de comparacion.

### 6. Evaluar el modelo final

```powershell
python -m src.evaluation
```

La evaluacion se realiza una sola vez sobre el conjunto test reservado. Se generan metricas, informe por clase, matriz de confusion, curva precision-recall e importancia por permutacion de las variables originales. La importancia describe asociacion predictiva en esta muestra, no causalidad.

### 7. Ejecutar el flujo entero

```powershell
python -m src.data_processing
python -m src.training
python -m src.evaluation
```

Orden equivalente en Jupyter:

1. `notebooks/01_Fuentes.ipynb`
2. `notebooks/02_LimpiezaEDA.ipynb`
3. `notebooks/03_Entrenamiento_Evaluacion.ipynb`

Abre los notebooks desde la carpeta del proyecto para que las rutas relativas funcionen:

```powershell
jupyter notebook
```

### 8. Revisar resultados y redactar conclusiones

- `models/model_comparison.csv`: mejor resultado de validacion cruzada por modelo.
- `models/grid_search_results.csv`: resultados de cada combinacion probada.
- `models/evaluation_metrics.json` y `models/classification_report.json`: evaluacion final.
- `models/confusion_matrix.png` y `models/precision_recall_curve.png`: graficos para interpretar errores y precision/recall.
- `models/permutation_importance.csv`: variables mas utiles para la prediccion en el muestreo evaluado.
- `docs/memoria.md` y `docs/presentacion.md`: guia para documentar conclusiones y preparar la exposicion.
- `docs/presentacion_ampliada.pptx` y `docs/presentacion_ampliada.pdf`: presentacion visual ampliada de 16 diapositivas, con explicacion detallada del entrenamiento, graficas y notas para una exposicion de 15 minutos.

Compara precision y recall en la clase positiva: si se contacta a muchas personas que no se suscriben, hay mas coste comercial; si se dejan fuera posibles suscriptores, baja la oportunidad de conversion. La decision del umbral depende de esos costes y debe justificarse con el negocio, no solo con accuracy.

### Resultado de esta ejecucion

Con la particion fija y el umbral predeterminado 0,5, `HistGradientBoostingClassifier` obtuvo el mejor average precision medio en validacion cruzada (**0,449**). En el test reservado (9.043 casos) obtuvo **average precision 0,467**, **ROC AUC 0,805**, **precision 0,626**, **recall 0,235** y **F1 0,342**. La matriz de confusion muestra 249 verdaderos positivos, 149 falsos positivos y 809 falsos negativos.

La accuracy fue 0,894, pero no debe interpretarse sola: el conjunto de prueba tiene 1.058 suscriptores reales y el umbral actual solo detecta 249. El modelo tiene capacidad para priorizar prospectos, pero con este umbral deja sin detectar a la mayoria de los suscriptores. Para una decision comercial, explora un umbral con datos de validacion y costes definidos; no lo optimices sobre el test reservado.

## Estructura

```text
Proyecto_ML/
|-- data/
|   |-- raw/          # ZIP y CSV original descargados
|   |-- processed/    # Datos limpios, antes de dividir
|   |-- train/        # Particion de entrenamiento
|   |-- test/         # Particion reservada para la evaluacion final
|-- notebooks/
|   |-- 01_Fuentes.ipynb
|   |-- 02_LimpiezaEDA.ipynb
|   |-- 03_Entrenamiento_Evaluacion.ipynb
|-- src/
|   |-- data_processing.py
|   |-- training.py
|   |-- evaluation.py
|-- models/           # Modelos, metricas, tablas y graficos generados
|-- docs/
|   |-- memoria.md
|   |-- presentacion.md
|   |-- presentacion_ampliada.pptx
|   |-- presentacion_ampliada.pdf
|-- Proyecto_ML_final.ipynb  # consigna original recibida
|-- requirements.txt
|-- README.md
```

Los datos y modelos se generan al ejecutar el flujo y no son necesarios para instalar el proyecto. El archivo UCI original permanece en `data/raw/`; los artefactos generados pueden reconstruirse con los comandos anteriores.

## Limitaciones y siguientes pasos

- La clase positiva es minoritaria; una accuracy alta por si sola puede ocultar un recall insuficiente.
- Las relaciones del dataset son observacionales. La importancia de una variable no implica que intervenir sobre ella cause mas suscripciones.
- El dataset procede de una institucion y campanas concretas, por lo que puede no representar a otros clientes, paises o periodos. Antes de usar un modelo en produccion habria que revisar sesgos, privacidad, deriva temporal, calibracion y normativa.
- El umbral 0,5 es el valor predeterminado del clasificador, no una politica comercial optimizada. Un siguiente experimento seria elegirlo en validacion en funcion del coste de contacto y medir su impacto con una prueba temporal.
- Algunas variables describen informacion disponible durante la campana. El uso real debe definir claramente el instante de prediccion y excluir cualquier dato que no estuviera disponible en ese momento.

## Referencias

- Moro, S., Cortez, P. y Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems.
- [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).
