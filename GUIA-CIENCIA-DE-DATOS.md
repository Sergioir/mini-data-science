# Ciencia de datos, machine learning y redes neuronales — una introducción

Esta guía es para quien llega a **Don Claude** atraído por el tema pero sin formación técnica previa, y también para quien ya sabe programar pero quiere una referencia rápida de los conceptos que el framework pone en práctica. No hace falta leerla entera para usar la herramienta — pero ayuda a entender qué está pasando cuando pulsas "Entrenar".

## 1. ¿Qué es la ciencia de datos?

La ciencia de datos es, en esencia, el oficio de convertir datos en bruto (una tabla de ventas, un historial de precios, un conjunto de fotos) en algo útil: una explicación, una predicción o una decisión. El proceso típico tiene tres fases, y las tres están representadas en Don Claude:

1. **Limpieza y preparación** — los datos reales casi nunca vienen listos: hay huecos, columnas de texto que un modelo no entiende directamente, escalas distintas entre variables. Esto es el paso 2 del framework (imputar valores faltantes, codificar categorías, etc.).
2. **Modelado** — aplicar un algoritmo que encuentra patrones en esos datos. Es el paso 3, con todas las pestañas (árbol, k-means, redes neuronales...).
3. **Evaluación** — comprobar si lo que el modelo "aprendió" realmente generaliza a datos que no ha visto, y no es solo memorización. Por eso el framework siempre separa una parte de los datos como *test* antes de entrenar.

El **machine learning** (aprendizaje automático) es la parte de la ciencia de datos que se ocupa del paso 2 y 3: en vez de programar reglas a mano ("si la temperatura supera 30°, entonces..."), se le muestran ejemplos al algoritmo y este ajusta sus propios parámetros para acercarse al resultado correcto.

## 2. Aprendizaje supervisado vs. no supervisado

Esta es la distinción más importante en machine learning, y la que determina qué pestaña de Don Claude te conviene usar.

### Aprendizaje supervisado

Hay una **variable objetivo** (lo que quieres predecir) y ejemplos donde ya se sabe la respuesta correcta. El modelo aprende la relación entre las demás columnas (las *features*, o variables predictoras) y esa columna objetivo, comparando su predicción con la respuesta real y corrigiéndose.

Es supervisado porque, como un estudiante con las respuestas del examen anterior, el modelo tiene con qué comparar y corregir su error en cada ejemplo.

Dos tipos de problema:

- **Clasificación**: la variable objetivo es una categoría (¿este correo es spam o no?, ¿a qué especie pertenece esta planta?).
- **Regresión**: la variable objetivo es un número continuo (¿cuánto costará esta casa?, ¿cuál será la temperatura mañana?).

En Don Claude son supervisados: el **árbol de decisión**, la **red neuronal supervisada** (MLP), la **red profunda desde cero**, la **regresión/ecuación**, y **SVM**. Todos piden que elijas una "variable objetivo" en el paso 2.

### Aprendizaje no supervisado

No hay variable objetivo ni respuestas correctas de antemano. El algoritmo busca estructura, agrupaciones o patrones **por su cuenta**, solo mirando cómo se parecen o difieren los datos entre sí.

Es como pedirle a alguien que ordene una caja de fotos por similitud sin decirle según qué criterio — el algoritmo decide qué hace que unos casos se parezcan a otros.

En Don Claude son no supervisados: **K-Means** (agrupa filas parecidas en *clusters*), la **red neuronal no supervisada / autoencoder** (comprime los datos buscando su estructura interna), la **extracción de patrones** (correlaciones entre variables) y la **detección de outliers** (qué filas se salen del patrón general).

Un caso intermedio interesante es el **análisis de autocorrelación**: no predice nada por sí solo, pero te dice si una serie temporal tiene estructura aprovechable antes de intentar modelarla de forma supervisada.

### ¿Cómo se qué usar?

La pregunta clave es: *¿tengo una columna con la respuesta correcta para casos pasados, y quiero predecirla para casos nuevos?* Si sí, es supervisado. Si lo que quieres es entender la forma de tus datos, agrupar casos parecidos o detectar anomalías sin tener una "respuesta correcta" predefinida, es no supervisado.

## 3. Un vistazo a las redes neuronales

Las redes neuronales son uno de los algoritmos disponibles tanto para aprendizaje supervisado como no supervisado — no son una categoría aparte, sino una familia de modelos particularmente flexible, inspirada (de forma muy libre) en cómo se conectan las neuronas biológicas.

### La unidad básica

Una neurona artificial hace algo simple: toma varios números de entrada, los combina con una **suma ponderada** (cada entrada multiplicada por un "peso" que indica su importancia, más un término de sesgo), y pasa el resultado por una **función de activación** que decide cuánto "se activa" esa neurona. Una red es, literalmente, muchas de estas unidades conectadas en capas.

- **Capa de entrada**: recibe tus variables (una neurona por columna, después de limpiar y codificar los datos).
- **Capas ocultas**: combinan y recombinan esa información. Más capas y más neuronas por capa dan al modelo más capacidad para representar relaciones complejas y no lineales — a cambio de necesitar más datos y más cuidado para no sobreajustar.
- **Capa de salida**: entrega la predicción (una probabilidad por clase, en clasificación; un número, en regresión).

### Cómo aprende: descenso de gradiente y backpropagation

Al principio los pesos de la red son aleatorios, así que sus predicciones son básicamente ruido. Aprender consiste en repetir un ciclo:

1. **Forward pass**: los datos atraviesan la red capa por capa hasta producir una predicción.
2. **Cálculo del error**: se compara la predicción con el valor real (solo es posible en modo supervisado, o contra la propia entrada reconstruida en un autoencoder).
3. **Backpropagation** ("propagación hacia atrás"): el error se reparte hacia atrás, capa por capa, calculando cuánto contribuyó cada peso individual a ese error.
4. **Descenso de gradiente**: cada peso se ajusta un poquito en la dirección que reduciría el error, con un tamaño de paso llamado **tasa de aprendizaje** (*learning rate*). Demasiado grande y el entrenamiento diverge; demasiado pequeño y tarda una eternidad en converger.

Esto se repite miles de veces (cada repetición completa sobre los datos es una **época**) hasta que el error deja de bajar de forma significativa.

El módulo **"Red profunda (desde cero)"** de Don Claude implementa exactamente este ciclo con numpy puro, sin ninguna librería de deep learning de por medio — es la forma más directa de ver el algoritmo trabajando, capa por capa. Incluye además variantes más sofisticadas del paso 4: **momentum** (suaviza la dirección de ajuste promediando pasos recientes) y **Adam** (adapta el tamaño de paso por cada peso individualmente, el mismo optimizador que usan las librerías profesionales).

### Sobreajuste, el enemigo común

Un modelo (de red neuronal o de cualquier otro tipo) puede "memorizar" los datos de entrenamiento en vez de aprender el patrón general — funciona perfecto en los ejemplos que ya vio y mal en los nuevos. Por eso Don Claude separa siempre un conjunto de **test** que el modelo no toca durante el entrenamiento, y en los modos de "autoconfiguración" añade además un conjunto de **validación** para elegir la arquitectura sin hacer trampa mirando el test de antemano. La **regularización L2** (llamada `alpha` en el framework) es otra herramienta contra el sobreajuste: penaliza los pesos muy grandes, que son los que suelen hacer que un modelo extrapole mal fuera de los datos que conoce.

## 4. Mapa rápido: módulo de Don Claude → concepto

| Módulo | Tipo | Idea central |
|---|---|---|
| Árbol de decisión | Supervisado | Reglas de tipo "si-entonces" aprendidas automáticamente, fáciles de leer. |
| K-Means | No supervisado | Agrupa filas parecidas en *k* grupos según distancia numérica. |
| Red neuronal supervisada (MLP) | Supervisado | Red neuronal clásica (scikit-learn) para clasificar o predecir un número. |
| Red neuronal no supervisada (autoencoder) | No supervisado | Comprime los datos a 2D para revelar su estructura sin usar etiquetas. |
| Extracción de patrones | No supervisado | Correlaciones/covarianzas: qué variables se mueven juntas. |
| Ecuación / regresión | Supervisado | Regresión lineal o logística con la fórmula explícita como resultado. |
| Red profunda (desde cero) | Supervisado | El mismo algoritmo de una red neuronal, implementado a mano para verlo por dentro. |
| Outliers (Isolation Forest) | No supervisado | Qué filas se comportan de forma anómala respecto al resto. |
| SVM | Supervisado | Busca el límite óptimo entre clases (o el mejor ajuste, en regresión). |
| Autocorrelación / ADF | Diagnóstico previo | Si una serie temporal tiene estructura predecible antes de modelarla. |
| CNN de imágenes (`index.html`) | Supervisado | Clasifica imágenes completas por categoría. |
| Escaneo profundo en mosaico (`retales.html`) | Supervisado | Igual que la CNN, pero troceando cada imagen para no perder detalles pequeños. |

## 5. Para seguir profundizando

Esta guía se queda deliberadamente en la superficie. Si quieres ir más allá, busca estos términos con el nombre exacto que usa el framework: *one-hot encoding*, *train/test split*, *validation set*, *silhouette score*, *softmax*, *ReLU*, *weight decay*, *Adam optimizer*. Todos aparecen literalmente en el código y en las descripciones de cada módulo dentro de la propia interfaz.
