# Memoria del proyecto

## 1. Resumen ejecutivo

Este proyecto estima si un cliente suscribira un deposito a plazo tras una llamada de marketing. El objetivo es priorizar el trabajo comercial y estudiar los compromisos entre encontrar mas suscriptores y limitar contactos sin conversion. Es un ejercicio predictivo: no demuestra que una variable cause la suscripcion.

## 2. Datos

- **Fuente:** UCI Machine Learning Repository, Bank Marketing.
- **Adquisicion:** descarga del ZIP oficial mediante `src/data_processing.py`.
- **Tamano original:** 45.211 filas x 17 columnas.
- **Objetivo:** `y` (si/no), transformado a 1/0.
- **Licencia, condiciones y ficha de la fuente:** comprobarlas en la pagina UCI antes de redistribuir o usar comercialmente los datos.

## 3. Preparacion y control de fuga

Se conservan los ficheros originales, se eliminan duplicados exactos y se crea `previously_contacted` a partir de `pdays`; el sentinel `pdays = -1` se convierte en ausente para imputarlo dentro del pipeline. `duration` se excluye porque solo se conoce al finalizar la llamada y podria revelar informacion posterior al momento de prediccion. Las categorias `unknown` se mantienen como categorias explicitas. La imputacion, el escalado y la codificacion se aprenden dentro de cada fold.

## 4. Metodologia

La particion es estratificada y reproducible: 80% entrenamiento y 20% prueba. Se usa validacion cruzada estratificada de 3 folds y `GridSearchCV` para comparar una regresion logistica, un arbol de decision, Random Forest, Extra Trees e HistGradientBoosting. Un clasificador Dummy establece una referencia. La metrica de seleccion es average precision, apropiada para comparar rankings cuando la clase positiva es minoritaria.

## 5. Resultados

La comparacion en validacion selecciono HistGradientBoostingClassifier (average precision medio 0,449; desviacion entre folds 0,0042). El conjunto test reservado contiene 9.043 observaciones, 1.058 de ellas positivas. Resultados con umbral 0,5:

| Metrica | Test |
|---|---:|
| Average precision | 0,467 |
| ROC AUC | 0,805 |
| Precision (suscripcion) | 0,626 |
| Recall (suscripcion) | 0,235 |
| F1 (suscripcion) | 0,342 |
| Accuracy | 0,894 |
| Balanced accuracy | 0,608 |

La matriz de confusion contiene 7.836 verdaderos negativos, 149 falsos positivos, 809 falsos negativos y 249 verdaderos positivos. Aunque accuracy parece alta, el modelo detecta solo cerca del 24% de las suscripciones reales con el umbral actual; por tanto, no es suficiente para una politica que busque encontrar a la mayoria de potenciales suscriptores.

La curva precision-recall y la matriz se guardan en `models/`; la comparacion por modelo, metricas completas y las importancias por permutacion tambien estan guardadas ahi. No presentar los resultados de validacion como rendimiento final: las cifras en test corresponden al conjunto reservado y son la estimacion final de este experimento.

## 6. Interpretacion de negocio

Explicar que significa cada falso positivo (contacto sin conversion) y falso negativo (suscriptor potencial no priorizado) para la campana. La curva precision-recall permite valorar distintos umbrales; el umbral debe elegirse con costes y capacidad comercial y ajustarse usando validacion, nunca optimizando sobre el conjunto test.

La importancia por permutacion mide cuanto cae average precision al alterar una variable en una muestra de test. Puede reflejar asociaciones, correlaciones y particularidades de la muestra; no es una explicacion causal.

## 7. Limitaciones y siguientes pasos

Validar el modelo con una particion temporal, medir calibracion, estudiar equidad y deriva de datos, estimar costes de falsos positivos/falsos negativos y establecer una politica de umbral antes de cualquier despliegue. Documentar la fecha de la campana y la disponibilidad real de cada variable.
