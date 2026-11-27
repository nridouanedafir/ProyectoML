# Guia paso a paso: entender y ejecutar el proyecto

Esta guia esta pensada para ejecutar el proyecto por primera vez en un ordenador con Windows. No hace falta descargar un dataset manualmente ni saber programar para seguir las instrucciones. Se recomienda ejecutar cada paso en orden.

## 1. Que hace este proyecto

El proyecto usa datos publicos de llamadas de marketing bancario para entrenar un modelo que estima si un cliente suscribira un deposito a plazo (`y = yes`) o no (`y = no`). Es un problema de **clasificacion binaria**.

El modelo puede ayudar a ordenar clientes para una campana, pero no demuestra que llamar a una persona cause una suscripcion. Tampoco se debe usar como unica base para excluir clientes.

El dataset se obtiene del [repositorio UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) y tiene 45.211 filas y 17 columnas en su version original. Supera el requisito de la consigna de 1.000 filas y 10 campos.

## 2. Que necesitas

- Un ordenador con Windows 10 u 11.
- Conexion a internet para descargar los datos la primera vez.
- Python 3.10 o posterior. Si aun no lo tienes, instalalo desde [python.org](https://www.python.org/downloads/windows/) y selecciona la opcion de anadir Python al `PATH` durante la instalacion.
- Visual Studio Code, opcional pero recomendable para abrir los notebooks.

Para comprobar si Python esta disponible, abre **PowerShell** y escribe:

```powershell
py --version
```

Debe aparecer una version de Python 3.10 o superior. Si el comando `py` no existe, prueba:

```powershell
python --version
```

En los pasos siguientes puedes sustituir `py` por `python` si ese es el comando que funciona en tu ordenador.

## 3. Abrir la carpeta correcta

La carpeta del proyecto contiene `README.md`, `requirements.txt`, `src`, `notebooks`, `data` y `models`. La terminal debe estar situada en esa carpeta (la carpeta raiz del proyecto), no dentro de `src` o `notebooks`.

En PowerShell, ejecuta:

```powershell
Set-Location "C:\Users\Nuria\OneDrive\Desktop\Nueva carpeta\Nueva carpeta\Trabajo\proyectos\Proyecto_ML"
```

Si guardaste el proyecto en otro sitio, cambia la ruta por la ubicacion real. Para verificar que estas en el lugar correcto:

```powershell
Get-ChildItem
```

Debes ver, entre otros, `README.md`, `requirements.txt`, `src` y `notebooks`.

Tambien puedes abrir esa carpeta desde VS Code: **File > Open Folder...**. Luego abre una terminal integrada con **Terminal > New Terminal**; normalmente empezara en la carpeta del proyecto.

## 4. Crear un entorno e instalar las dependencias

Desde PowerShell, en la carpeta raiz del proyecto, ejecuta:

```powershell
py -m venv .venv
```

Esto crea un entorno de Python separado para este proyecto. Activarlo evita instalar sus bibliotecas en otros proyectos:

```powershell
.\.venv\Scripts\Activate.ps1
```

Si la activacion funciona, normalmente aparecera `(.venv)` al principio de la linea de PowerShell. A continuacion, instala las bibliotecas necesarias:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

La instalacion se hace una sola vez por entorno. Si PowerShell muestra que no permite ejecutar `Activate.ps1`, no hace falta cambiar la politica del ordenador: puedes usar directamente el Python del entorno, sin activarlo:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

En ese caso, usa tambien `.\.venv\Scripts\python.exe` en lugar de `python` en los comandos de las siguientes secciones. Otra alternativa es abrir una terminal **Command Prompt** y activar con `.\.venv\Scripts\activate.bat`.

### Si estas usando Git Bash (MINGW64)

El comando `.\.venv\Scripts\Activate.ps1` es exclusivo de PowerShell; Git Bash lo interpreta como si fuera el nombre de un comando y por eso muestra `command not found`. En Git Bash, activa el mismo entorno con:

```bash
source .venv/Scripts/activate
```

Si todavia no has creado el entorno, hazlo primero desde la raiz del proyecto:

```bash
py -m venv .venv
source .venv/Scripts/activate
```

Si `py` no esta disponible en Git Bash, prueba `python -m venv .venv`. Una vez activado, instala dependencias y ejecuta los comandos de las secciones siguientes desde esa misma terminal. En Git Bash se usa `source` y `/`; no copies literalmente los comandos PowerShell con `.\` y `\`.

## 5. Descargar y revisar los datos

Ejecuta:

```powershell
python -m src.data_processing
```

La primera vez se necesita internet. El programa descarga el ZIP oficial de UCI, extrae el CSV y revisa que existan al menos 1.000 filas, 10 columnas y la variable objetivo `y`.

Los archivos se guardan en:

- `data/raw/bank-marketing.zip`: descarga original.
- `data/raw/bank-full.csv`: CSV original, sin transformar.

Al finalizar deberias ver un mensaje con las dimensiones del dataset. En esta ejecucion se observaron 45.211 filas y 17 columnas. En ejecuciones posteriores, si el CSV original ya existe, se reutiliza sin volver a descargarlo.

## 6. Limpiar los datos y hacer el analisis exploratorio

Para ver tablas y graficos, abre el notebook `notebooks/02_LimpiezaEDA.ipynb` y ejecuta sus celdas de arriba a abajo. En Jupyter, **Shift+Enter** ejecuta la celda seleccionada y pasa a la siguiente.

La preparacion que aplica el codigo:

1. Elimina filas completamente duplicadas.
2. Convierte la respuesta `y` de `no`/`yes` a `0`/`1`.
3. Crea `previously_contacted`, que indica si el cliente ya habia sido contactado.
4. Interpreta `pdays = -1` como ausencia de contacto previo y deja los demas valores de `pdays` disponibles para imputacion.
5. Excluye `duration`: la duracion de una llamada solo se conoce cuando la llamada ha terminado. Usarla para decidir a quien llamar antes de la llamada filtraria informacion que no estaria disponible en el momento real de prediccion.
6. Conserva categorias como `unknown`; no las trata automaticamente como errores o como filas que haya que borrar.

El conjunto limpio se guarda en `data/processed/bank_marketing_processed.csv`. La imputacion de valores faltantes, el escalado y la codificacion de categorias se realizan despues dentro del pipeline de entrenamiento, para aprender esas transformaciones unicamente con datos de entrenamiento.

Si prefieres ejecutar la limpieza sin abrir el notebook:

```powershell
python -c "from src.data_processing import process_data; process_data()"
```

## 7. Entrenar y comparar los modelos

Ejecuta:

```powershell
python -m src.training
```

Este paso:

1. Divide los datos en entrenamiento (80%) y prueba (20%), manteniendo las proporciones de las clases y usando una semilla fija para que la division sea reproducible.
2. Guarda las particiones en `data/train/train.csv` y `data/test/test.csv`.
3. Compara cinco modelos supervisados: regresion logistica, arbol de decision, Random Forest, Extra Trees e HistGradientBoosting. Un modelo Dummy sirve como referencia sencilla.
4. Usa `Pipeline` para encadenar la imputacion, el escalado/codificacion y el clasificador.
5. Usa `GridSearchCV` y validacion cruzada estratificada de 3 particiones para comparar hiperparametros. La metrica de seleccion es **average precision**, util cuando hay menos respuestas positivas que negativas.
6. Guarda los modelos, la comparacion y el modelo elegido en `models/`.

El conjunto de prueba se reserva para el paso siguiente; no se usa para escoger los hiperparametros.

## 8. Evaluar el modelo final

Ejecuta:

```powershell
python -m src.evaluation
```

Se evalua el modelo seleccionado sobre el conjunto test reservado y se guardan metricas, una matriz de confusion, una curva precision-recall y un analisis de importancia por permutacion.

Para ver esos graficos y resultados dentro de Jupyter, abre `notebooks/03_Entrenamiento_Evaluacion.ipynb`. Ejecuta las celdas en orden. El notebook tambien entrena modelos, asi que si ya ejecutaste `src.training`, puedes omitir la primera celda de entrenamiento y ejecutar la celda de evaluacion.

## 9. Ejecutar el proceso entero desde PowerShell

Despues de instalar las dependencias y situarte en la carpeta del proyecto, ejecuta estos comandos **en este orden**:

```powershell
python -m src.data_processing
python -m src.training
python -m src.evaluation
```

Espera a que termine cada comando antes de iniciar el siguiente. El entrenamiento tarda mas que la descarga o la evaluacion. Ejecutar el flujo de nuevo reemplaza los CSV procesados, las particiones y los artefactos generados por una ejecucion reproducible con la misma semilla.

## 10. Ejecutar el proceso usando los notebooks

Con el entorno activado y desde la carpeta raiz, inicia Jupyter:

```powershell
python -m jupyter notebook
```

En la pagina del navegador que se abre, entra en `notebooks` y abre:

1. `01_Fuentes.ipynb`: descarga y examina el dataset.
2. `02_LimpiezaEDA.ipynb`: explora y prepara los datos.
3. `03_Entrenamiento_Evaluacion.ipynb`: compara, entrena y evalua los modelos.

Ejecuta las celdas desde la primera hasta la ultima. No cambies el directorio de trabajo: los notebooks importan codigo desde `src` y guardan sus resultados en la raiz del proyecto.

Para detener Jupyter, vuelve a la ventana de PowerShell donde se inicio y pulsa **Ctrl+C**; confirma con `y` si lo solicita.

## 11. Donde encontrar los resultados

Los resultados principales aparecen en `models/`:

| Archivo | Que contiene |
|---|---|
| `model_comparison.csv` | Mejor puntuacion de validacion cruzada para cada uno de los cinco modelos. |
| `grid_search_results.csv` | Puntuacion obtenida por cada combinacion de hiperparametros. |
| `training_summary.json` | Modelo elegido, puntuacion de validacion y tamano de las particiones. |
| `final_model.joblib` | Pipeline completo seleccionado, listo para cargar desde Python. |
| `evaluation_metrics.json` | Metricas finales calculadas con el conjunto test. |
| `classification_report.json` | Precision, recall, F1 y cantidad de casos por clase. |
| `confusion_matrix.png` | Aciertos y errores del clasificador en test. |
| `precision_recall_curve.png` | Compromiso entre precision y recall para distintos umbrales. |
| `permutation_importance.csv` | Variables que mas influyen en las predicciones de esta muestra. |

Tambien se guardan los cinco pipelines de los modelos en archivos `trained_model_*.joblib`.

## 12. Como leer las metricas

- **Precision:** de los clientes que el modelo predijo como posibles suscriptores, que proporcion realmente se suscribio. Una precision baja puede implicar llamadas innecesarias.
- **Recall:** de todos los que realmente se suscribieron, a cuantos detecto el modelo. Un recall bajo implica perder oportunidades.
- **F1:** resumen que combina precision y recall; es alto cuando ambas son razonables.
- **Average precision:** resume el comportamiento de precision y recall al cambiar el umbral y se usa para comparar modelos en este conjunto desequilibrado.
- **Matriz de confusion:** separa predicciones correctas y errores, en numero de clientes.
- **Importancia por permutacion:** estima cuanto empeora la metrica al desordenar una variable. Es una asociacion predictiva, no demuestra causa y efecto.

En la ejecucion comprobada, el mejor modelo fue `HistGradientBoostingClassifier`: average precision de validacion **0,449** y de test **0,467**. En test obtuvo precision **0,626**, recall **0,235** y F1 **0,342** con el umbral predeterminado 0,5.

La matriz de confusion contiene 7.836 verdaderos negativos, 149 falsos positivos, 809 falsos negativos y 249 verdaderos positivos. Por ello, aunque la accuracy es aproximadamente 0,894, el modelo solo detecta alrededor del 24% de las suscripciones reales con ese umbral. La accuracy por si sola no cuenta toda la historia, porque la mayoria de los casos son no suscripciones.

La curva precision-recall muestra como cambia la precision a medida que se intenta recuperar mas suscriptores (recall). Un umbral distinto podria aumentar el recall a costa de mas falsos positivos. La eleccion depende de la capacidad y del coste de la campana; si se quiere experimentar, el umbral se debe elegir con datos de validacion, no optimizando el conjunto test.

## 13. Problemas frecuentes

### `py` o `python` no se reconoce

Instala Python 3.10 o posterior y vuelve a abrir PowerShell. Prueba `py --version` y `python --version`. Si solo funciona uno, utiliza ese comando en toda la guia.

### `Activate.ps1` no se puede ejecutar

No cambies la politica global del ordenador. Sigue las instrucciones de la seccion 4 y ejecuta Python directamente con `.\.venv\Scripts\python.exe`.

### `No module named src`

La terminal no esta en la raiz del proyecto. Ejecuta `Set-Location` con la ruta correcta, comprueba que ves la carpeta `src` con `Get-ChildItem` e intenta de nuevo.

### `No module named pandas` (o de otro paquete)

Comprueba que activaste `.venv` y vuelve a instalar las dependencias con `python -m pip install -r requirements.txt`. Si no activaste el entorno, usa `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

### No se puede descargar el dataset

Comprueba la conexion a internet e intenta de nuevo:

```powershell
python -m src.data_processing
```

El programa muestra un error si no logra descargar o leer el archivo. No edites manualmente los datos para sortear el problema; revisa la conectividad y vuelve a ejecutar.

### El notebook no encuentra `src`

Inicia Jupyter desde la raiz del proyecto con `python -m jupyter notebook`. No lo inicies desde la carpeta `notebooks`.

## 14. Orden recomendado para presentar el trabajo

1. Explicar el problema de negocio y para que serviria priorizar llamadas.
2. Presentar la fuente, el tamano de los datos y la variable que se predice.
3. Resumir la limpieza y por que se excluye `duration`.
4. Explicar que se compararon cinco modelos con pipeline y validacion cruzada.
5. Mostrar las metricas del test, la matriz de confusion y la curva precision-recall.
6. Traducir falsos positivos y falsos negativos a costes y oportunidades de negocio.
7. Cerrar con las limitaciones: desequilibrio de clases, recall bajo con el umbral actual, representatividad y necesidad de validar antes de un uso real.

No afirmes que el modelo aumenta ventas o genera ROI: este proyecto mide prediccion, no el efecto causal de usar el modelo en una campana real.
