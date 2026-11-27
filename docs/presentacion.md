# Guion para la presentacion ampliada

Este guion sigue el mismo orden que las 16 diapositivas de [presentacion_ampliada.pptx](./presentacion_ampliada.pptx) y [presentacion_ampliada.pdf](./presentacion_ampliada.pdf). Las frases entre comillas son una propuesta de lo que puedes decir; puedes expresarlas con tus propias palabras.

## Diapositiva 1 — Prediccion de suscripcion

> Hola. Voy a presentar un proyecto que utiliza datos de llamadas de marketing de un banco. Vamos a ver si un programa puede ayudar a ordenar a los posibles clientes según quiénes podrían estar más interesados en contratar un depósito.

## Diapositiva 2 — El reto: decidir a quien llamar primero

> El equipo del banco tiene un tiempo limitado para llamar a sus clientes. La pregunta es si podemos usar los datos de campañas anteriores para ordenar la lista y revisar primero algunos contactos.
>
> La idea no es descartar a nadie ni dejar que el programa decida por las personas. Queremos estudiar si puede ayudar al equipo y, para saber si realmente aporta valor, habría que compararlo con la forma actual de trabajar.

## Diapositiva 3 — Como podria usarse en una campana

> Este dibujo muestra una posible forma de utilizar el modelo. Primero se le dan datos disponibles antes de llamar. Después asigna una puntuación y ordena la lista. Una persona del equipo revisaría esa lista y decidiría cómo actuar. Finalmente, se mediría si el método ayuda.
>
> Esto es solo una propuesta: el proyecto no crea una aplicación para el banco ni prueba el modelo en una campaña real.

## Diapositiva 4 — Datos: una clase positiva minoritaria

> Usamos un conjunto público de UCI con 45.211 casos y 17 columnas. La respuesta que queremos predecir es `y`: indica si la persona se suscribió o no.
>
> Aproximadamente 12 de cada 100 personas se suscribieron. Es decir, hay muchos más “no” que “sí”. Los datos son de campañas pasadas y concretas, así que no podemos asumir que representen a todos los bancos o a futuras campañas. No había filas duplicadas exactas.

## Diapositiva 5 — EDA: que vemos antes de entrenar

> Antes de crear el modelo, miramos los datos y algunos gráficos. Por ejemplo, la proporción de suscripciones cambia según el mes. También revisamos las edades, los contactos y cuántas personas respondieron sí o no.
>
> Estas diferencias nos ayudan a hacer preguntas, pero no prueban que el mes sea la causa de una suscripción. Puede haber otros motivos detrás de esos patrones.

## Diapositiva 6 — Preparacion: representar datos sin fuga

> Para preparar los datos, convertimos la respuesta “sí” y “no” en 1 y 0. `pdays = -1` significa que no hubo una llamada anterior, así que creamos una columna que indica si la persona ya había sido contactada.
>
> Quitamos `duration`, la duración de la llamada, porque solo se conoce cuando la llamada ha terminado. Si queremos decidir a quién llamar antes de la llamada, no podemos usar un dato que solo conoceremos después. Conservamos `unknown` como una categoría, sin tratarla automáticamente como un dato perdido.

## Diapositiva 7 — Pipeline: preparacion consistente dentro de cada fold

> Las columnas numéricas y las categorías necesitan preparaciones distintas. Para las numéricas, rellenamos los valores que falten con la mediana y ponemos los números en una escala comparable. Para las categorías, usamos la categoría más frecuente cuando falta un valor y las convertimos a indicadores numéricos.
>
> El *pipeline* es una cadena que hace estos pasos y luego aplica el modelo. Aprende cómo preparar los datos usando solo la parte de entrenamiento de cada división. Así evitamos que el modelo vea por adelantado la información que se usará para comprobarlo.

## Diapositiva 8 — Separar para entrenar y medir sin contaminar

> Dividimos los datos en dos grupos. El 80%, que son 36.168 filas, sirve para entrenar y comparar los modelos. El otro 20%, 9.043 filas, se guarda para la evaluación final.
>
> Dentro del grupo de entrenamiento hacemos tres rondas de validación. En cada ronda usamos una parte distinta para comprobar el modelo y las otras partes para entrenarlo. El grupo de prueba se mantiene aparte hasta el final, como un examen que el modelo todavía no ha visto.

## Diapositiva 9 — Cinco familias: distintas formas de aprender

> Comparamos cinco tipos de modelos. La regresión logística busca una relación sencilla entre los datos y la respuesta. Un árbol aprende reglas. Random Forest y Extra Trees combinan varios árboles. HistGradientBoosting construye árboles en secuencia para mejorar los resultados anteriores.
>
> También probamos un modelo muy sencillo llamado Dummy. Es un punto de comparación: no aprende relaciones entre los datos, sino que usa la frecuencia general de respuestas.
>
> Como hay menos suscripciones que no suscripciones, algunos modelos dan más importancia a los casos de suscripción durante el aprendizaje. No inventamos filas nuevas.

## Diapositiva 10 — GridSearch: probar opciones de forma sistematica

> Cada modelo tiene opciones que cambian cómo aprende, por ejemplo, cuántas ramas puede tener un árbol. Probamos varias opciones de forma ordenada y repetimos la comparación en las tres rondas de validación.
>
> Para comparar usamos *average precision*. Dicho de forma sencilla, mide si el modelo tiende a poner a las personas que sí se suscribieron cerca del principio de la lista. Esta medida ayuda porque las suscripciones son una minoría. El porcentaje general de aciertos, por sí solo, podría dar una impresión equivocada.

## Diapositiva 11 — La busqueda selecciono HistGradientBoosting

> HistGradientBoosting obtuvo el mejor resultado medio durante la validación: 0,449. La variación entre las tres rondas fue pequeña, alrededor de 0,0042.
>
> El modelo Dummy obtuvo 0,117, parecido a la proporción de suscripciones. Los otros modelos quedaron entre esos resultados: Random Forest 0,437; Extra Trees 0,420; regresión logística 0,399; y árbol de decisión 0,334.
>
> Esto significa que HistGradientBoosting fue el mejor de los modelos que probamos para ordenar estos datos. No significa todavía que vaya a mejorar una campaña real.

## Diapositiva 12 — Test reservado: ranking util, recall limitado

> Ahora evaluamos el modelo elegido con los 9.043 casos que habíamos guardado.
>
> *Average precision* fue 0,467 y ROC AUC fue 0,805. Son dos formas de resumir qué tan bien distingue y ordena los casos.
>
> Para las cifras de precision y recall usamos un corte de 0,5: el modelo predice “sí” cuando su puntuación alcanza ese valor. De las personas que marcó como posibles suscriptoras, acertó aproximadamente 63 de cada 100. Pero solo encontró cerca de 1 de cada 4 personas que realmente se suscribieron.
>
> Por eso, aunque la accuracy —el porcentaje total de aciertos— fue 89,4%, no debemos mirar solo ese número. F1, que resume precision y recall, fue 0,342.

## Diapositiva 13 — Errores del modelo traducidos a contactos

> Esta diapositiva muestra cuatro resultados posibles. El modelo identificó correctamente a 249 personas que sí se suscribieron. Marcó como posibles suscriptoras a 149 personas que no lo hicieron. No identificó a 809 personas que sí se suscribieron. Y clasificó correctamente como no suscriptoras a 7.836 personas.
>
> En una campaña, los 149 casos podrían convertirse en llamadas que no terminan en suscripción. Los 809 casos son oportunidades que el modelo no señalaría con el corte actual. Para decidir qué error es más importante, el banco tendría que considerar el coste de las llamadas, el valor de una suscripción y el tiempo disponible del equipo.

## Diapositiva 14 — Que variables aportan senal predictiva

> Para esta parte, desordenamos una variable y observamos cuánto empeora el resultado del modelo. Si empeora bastante, esa variable estaba aportando información para ordenar los casos.
>
> En este análisis destacaron el resultado de campañas anteriores (`poutcome`), el mes, el canal de contacto y el día. Esto no significa que cambiar el mes o el canal vaya a causar una suscripción. Solo significa que esas variables ayudaron a reconocer patrones en estos datos.

## Diapositiva 15 — Antes de desplegar: medir el valor real

> Antes de usar el modelo en una campaña, habría que probarlo con datos más recientes y comprobar que sigue funcionando. También habría que revisar si sus puntuaciones son fiables, si los patrones han cambiado, y si se respetan la privacidad y la equidad.
>
> El banco tendría que decidir qué errores le cuestan más y cuántas llamadas puede hacer. Con esa información podría elegir qué puntuaciones revisar primero. Después se podría hacer una prueba pequeña y controlada, comparando el modelo con el proceso habitual.
>
> Este proyecto no ha hecho esa prueba. Por tanto, todavía no sabemos si el modelo aumenta las suscripciones, ahorra dinero o mejora los resultados comerciales.

## Diapositiva 16 — Conclusion: priorizar si; impacto aun por validar

> En conclusión, comparamos cinco modelos y encontramos uno que ordenó estos casos de prueba mejor que la referencia sencilla. Sin embargo, con el corte utilizado no encuentra a la mayoría de las personas que sí se suscribieron.
>
> El modelo puede servir como punto de partida para estudiar cómo organizar una lista, pero todavía hay que decidir el corte adecuado y probar si ayuda en una campaña real. Gracias. ¿Tienen alguna pregunta?

## Palabras utiles

- **Puntuacion:** número que el modelo asigna a un caso. Sirve para ordenar; no es una promesa.
- **Umbral o corte:** número que usamos para decidir cuándo el modelo predice “sí”. En esta evaluación usamos 0,5.
- **Precision:** entre las personas que el modelo marcó como “sí”, cuántas realmente dijeron “sí”.
- **Recall:** entre todas las personas que realmente dijeron “sí”, cuántas encontró el modelo.
- **Fuga de datos:** cuando el modelo recibe información que no debería conocer al hacer una predicción.
- **Causalidad:** demostrar que una acción produjo un resultado. Este proyecto encuentra patrones, pero no demuestra que llamar cause una suscripción.
