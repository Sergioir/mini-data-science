# Don Claude — Framework de Ciencia de Datos en el Navegador

**Don Claude** es una herramienta de ciencia de datos y machine learning que corre **enteramente en el navegador**, sin servidor y sin instalar nada. Carga Python científico real (pandas, numpy, scikit-learn, matplotlib) mediante [Pyodide](https://pyodide.org/) (Python compilado a WebAssembly) y añade redes neuronales con [TensorFlow.js](https://www.tensorflow.org/js). Como todo el cálculo ocurre en tu equipo, **tus datos nunca salen de él**.

> "Suelte aquí sus datos y extraiga su modelo científico."

## Archivos del repositorio

| Archivo | Qué es |
|---|---|
| `index.html` | La aplicación principal: sube un CSV/TSV/JSON/XML, límpialo, y entrena modelos supervisados y no supervisados sobre él. Incluye también un flujo independiente de clasificación de imágenes (CNN). |
| `retales.html` | Herramienta complementaria de **escaneo profundo de imágenes en mosaico**: en vez de reducir cada imagen entera (lo que diluye un detalle pequeño y localizado, como una mancha o un grano en una foto grande), trocea cada imagen en una cuadrícula de recortes a resolución nativa y entrena con cada recorte como muestra propia. Se enlaza directamente desde `index.html`. |

Ambos son archivos HTML autocontenidos: basta con abrirlos en un navegador moderno (Chrome/Edge recomendado para la carga de carpetas completas) o servirlos con GitHub Pages.

## ¿Qué se puede hacer con él?

**Sobre datos tabulares (CSV/TSV/JSON/XML):**

- Limpieza: valores faltantes (eliminar/imputar), codificación de categóricas (one-hot / label encoding), exclusión de columnas, y tratamiento correcto de series temporales (split cronológico sin mezclar futuro con pasado).
- Árbol de decisión (clasificación o regresión).
- K-Means (clustering).
- Red neuronal supervisada (MLP de scikit-learn), con modo manual o búsqueda automática de arquitectura/hiperparámetros.
- Red neuronal no supervisada (autoencoder en TensorFlow.js) para comprimir datos a 2D y detectar estructura sin etiquetas.
- Extracción de patrones (correlaciones/covarianzas entre variables).
- Regresión lineal/logística con la **ecuación explícita** resultante y su equivalente en JavaScript, lista para copiar y usar fuera del framework.
- Red neuronal **implementada desde cero** (solo numpy, sin sklearn ni TensorFlow) con forward pass, backpropagation manual, momentum, Adam real y búsqueda automática de configuración — pensada como recurso didáctico para ver el algoritmo por dentro.
- Detección de outliers (Isolation Forest).
- SVM (kernel lineal, RBF, polinómico, sigmoide), con exportación de ecuación cuando el kernel es lineal.
- Análisis de autocorrelación (ACF) y prueba de raíz unitaria (Dickey-Fuller aumentado) para series temporales.
- Conexión a una fuente de datos en vivo (una URL JSON pública) para aplicar un modelo ya entrenado sobre datos frescos, sin reentrenar.
- Exportación/importación de "proyecto" (`.json` con los datos y modelos elegidos) para retomar el trabajo sin volver a subir ni reentrenar nada.
- Informe imprimible (PDF vía impresión del navegador).

**Sobre imágenes:**

- Clasificación con una CNN entrenada en el navegador (TensorFlow.js), con etiquetado por carpeta, por `.zip` o por CSV de etiquetas.
- Escaneo profundo en mosaico (`retales.html`) para detectar características pequeñas y localizadas dentro de imágenes grandes.

## Cómo usarlo

1. Abre `index.html` en el navegador (doble clic, o publícalo con GitHub Pages).
2. Espera a que cargue el motor Python (Pyodide) — es la única carga inicial, después todo es instantáneo.
3. Sube tus datos o tus imágenes y sigue los pasos numerados de la interfaz.

No requiere cuenta, backend, ni claves de API (salvo que tú mismo conectes una fuente de datos en vivo que las requiera, lo cual queda fuera del alcance del framework).

## Nuevo en ciencia de datos o en machine learning?

Si el vocabulario de arriba (supervisado, no supervisado, redes neuronales, backpropagation...) te suena a chino, hay una introducción pensada justo para eso en [`GUIA-CIENCIA-DE-DATOS.md`](./GUIA-CIENCIA-DE-DATOS.md), que explica los conceptos de fondo antes de tocar la herramienta.

## Stack técnico

- [Pyodide](https://pyodide.org/) — Python + pandas, numpy, scikit-learn, matplotlib en WebAssembly.
- [TensorFlow.js](https://www.tensorflow.org/js) — redes neuronales (autoencoder, CNN) en el navegador.
- [Chart.js](https://www.chartjs.org/) — visualizaciones.
- [JSZip](https://stuk.github.io/jszip/) — carga de datasets de imágenes empaquetados en `.zip`.

## Privacidad

Todo el procesamiento —limpieza, entrenamiento, predicción— ocurre localmente en el navegador. No hay servidor propio ni envío de datos a terceros, salvo las llamadas explícitas que tú configures a una URL externa en el módulo de "datos en vivo".

## Licencia

_Pendiente de definir por el autor del repositorio._
