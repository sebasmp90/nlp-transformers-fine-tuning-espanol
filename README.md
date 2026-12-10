# Transformers, Continued Pretraining y Fine-Tuning en español

Tercera entrega del curso de Procesamiento de Lenguaje Natural (NLP) de la Maestría en Ciencia de Datos (UPB). Son tres laboratorios encadenados sobre texto financiero colombiano: primero se usan Transformers preentrenados sin entrenar nada, después se adapta un modelo generativo a un dominio nuevo (CPT) y al final se afina un encoder para una tarea de clasificación (SFT).

Los tres notebooks se ejecutaron en Google Colab con GPU Tesla T4 y conservan sus salidas.

| # | Notebook | Tema | Modelo principal |
|---|---|---|---|
| 1 | [`01_Lab_Transformers_Semana2.ipynb`](01_Lab_Transformers_Semana2.ipynb) | Embeddings contextuales, pipelines, NER, atención, zero-shot | BETO, RoBERTuito, XLM-RoBERTa XNLI |
| 2 | [`02_Lab_CPT_SmolLM2.ipynb`](02_Lab_CPT_SmolLM2.ipynb) | Continued pretraining (causal LM) en dos dominios | SmolLM2-135M |
| 3 | [`03_Lab_SFT_BETO.ipynb`](03_Lab_SFT_BETO.ipynb) | Fine-tuning supervisado para sentimiento | BETO (`dccuchile/bert-base-spanish-wwm-cased`) |

## 1. Transformers en la práctica

Parte del límite de los embeddings estáticos y recorre lo que un Transformer preentrenado resuelve sin entrenamiento adicional.

| Experimento | Resultado |
|---|---|
| GloVe: "bank" en dos oraciones | similitud 1.000 (mismo vector siempre) |
| BETO: "banco" financiero vs. "banco" del parque | similitud 0.855 (el vector cambia con la oración) |
| Sentimiento en 10 tweets financieros | 10/10; el más dudoso, el del DANE (neutro 0.53 vs. negativo 0.42) |
| NER en 5 noticias | entidades compuestas bien detectadas ("Banco de la Republica" ORG 1.00); cuatro nombres partidos en sub-palabras ("Medell" + "##in") |
| t-SNE de embeddings BETO | positivos, negativos y neutros quedan en franjas separadas sin supervisión |
| Zero-shot con 5 categorías nuevas | 2 aciertos claros; fraude y compra no reconocida terminaron como "consulta de información" |

Comparativa de modelos de sentimiento sobre los mismos 10 tweets:

| Modelo | Tamaño | Latencia (T4) | Accuracy | F1 macro |
|---|---|---|---|---|
| RoBERTuito (ES) | 415 MB | 0.330 s | 1.00 | 1.00 |
| BERT multilingüe 1-5★ | 638 MB | 0.214 s | 0.70 | 0.55 |
| RoBERTa Twitter (EN) | 475 MB | 0.929 s | 0.50 | 0.40 |

El modelo más pequeño, entrenado en tweets en español, supera a los más grandes. Con solo 10 ejemplos, el F1 perfecto es indicativo y no una estimación robusta.

## 2. Continued Pretraining con SmolLM2

Se entrena un modelo causal con `labels = input_ids` sobre bloques de 128 tokens, primero con tweets y luego, partiendo otra vez del modelo base, con 4.089 frases financieras en español (Financial PhraseBank multilingüe).

| Corpus | Perplexity antes | Perplexity después | Reducción |
|---|---|---|---|
| Tweets | 106.05 | 51.84 | 51.1% |
| Financiero | 49.20 | 21.78 | 55.7% |

La perplexity bajó a la mitad en ambos dominios, pero las generaciones siguen siendo incoherentes. Adoptan vocabulario y registro del dominio, pero el modelo de 135M parámetros no produce texto útil. Es una buena ilustración de que la perplexity mide la distribución de palabras y no la calidad del texto.

## 3. Supervised Fine-Tuning con BETO

Se compara un baseline (BETO congelado + regresión logística sobre mean pooling) contra el fine-tuning completo de `BertForSequenceClassification`, en tweets y en frases financieras.

| Dominio | Train / Test | Baseline F1 macro | SFT F1 macro | Ganancia | Clase más difícil |
|---|---|---|---|---|---|
| Tweets | 1.839 / 870 | 0.5926 | 0.6511 | +0.0585 | neutral (F1 0.50) |
| Financiero | 4.089 / 1.753 | 0.6198 | 0.6630 | +0.0432 | negativo (F1 0.32, recall 0.22) |

En el dominio financiero la accuracy es 0.79, pero la clase negativa (15% del train) casi no se detecta. El siguiente paso sería manejar el desbalance con pesos de clase o sobremuestreo.

## Correcciones respecto a la versión entregada

Esta copia de portafolio difiere de lo entregado en el curso en tres puntos, todos marcados dentro de los notebooks con la nota *"Corrección posterior a la entrega"*:

1. **Mapeo de etiquetas del dataset financiero (lab 3).** El dataset define `labels` como `ClassLabel(names=['neutral', 'positive', 'negative'])`, y en la entrega se usaron los nombres de los tweets (`negativo, neutral, positivo`). Se corrigieron los nombres del `classification_report` en el código y en la salida. Los valores y el F1 macro no cambian, pero la clase difícil resulta ser *negativo* y no *positivo*.
2. **Reflexiones reescritas con los números reales.** Algunas respuestas se habían redactado antes de ejecutar los notebooks. Ahora citan los resultados obtenidos: NER, atención, comparativa, clustering y zero-shot en el lab 1; la reflexión final en los labs 2 y 3.
3. **Signo de la mejora en CPT (lab 2).** La celda imprime "(negativo = mejoró)", pero la fórmula `(antes - después) / antes` da positivo cuando la perplexity baja. Se aclara en la reflexión; el código no se modificó.

## Notas técnicas

- La visualización interactiva de atención (bertviz `head_view`) y las barras de progreso de descarga se eliminaron porque GitHub no ejecuta JavaScript ni widgets. El resto de salidas, gráficos e imágenes se conservan. Para verla, abre el notebook en Colab y ejecuta la celda.
- Requiere GPU para entrenar en tiempos razonables: en Colab, *Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU*.
- Librerías principales: `transformers`, `datasets`, `torch`, `scikit-learn`, `gensim`, `bertviz`, `pandas`, `matplotlib`.

## Créditos

Los enunciados y el código base de los laboratorios son material del curso de NLP de la Maestría en Ciencia de Datos (UPB).

---

Sebastián Muñoz Palacio · Maestría en Ciencia de Datos, UPB
