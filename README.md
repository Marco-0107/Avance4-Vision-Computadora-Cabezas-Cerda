# Clasificación de marca y familia de modelo de vehículos con YOLO (Ultralytics) y OpenCV

**Taller de Introducción a Visión por Computadora · Avance 4 · Universidad del Bío-Bío**
Marco Cerda · Brian Cabezas

## Descripción del proyecto

Este proyecto implementa un **pipeline de inferencia** que identifica la **marca** y la **familia de modelo** de los
vehículos presentes en una imagen o video. Usa los dos clasificadores entrenados en el **Avance 3** (arquitectura
Ultralytics **YOLO26n-cls**):

| Modelo | Archivo | Clases | Datos de entrenamiento | Accuracy top-1 (validación) |
|---|---|---|---|---|
| Clasificador de marca | `modelos/clasificador_marca.pt` | 60 marcas | Stanford Cars + 1.068 recortes propios del campus UBB | 92,5 % |
| Clasificador de familia de modelo | `modelos/clasificador_familia.pt` | 196 familias | Stanford Cars + 27 familias propias del campus | 88,3 % |

Los archivos `.pt` son **copias exactas de los modelos en producción** del sistema Didunet (descargados del servidor;
hashes MD5 `b76500f0…` y `185b45bb…`).

### Flujo del pipeline (`inferencia.py`)

1. **Localización del vehículo**: un clasificador asigna una sola etiqueta a toda la imagen, por eso primero se ubica
   cada vehículo con el detector preentrenado de Ultralytics **YOLOv8s (COCO, clases car / bus / truck)**. Si no
   detecta ninguno, se clasifica la imagen completa.
2. **Recorte** de cada vehículo con un margen del 8 %.
3. **Clasificación** del recorte con los dos modelos del Avance 3 (top-3 de marca y de familia con su confianza).
4. **Control de coherencia**: se marca para revisión si la familia predicha no pertenece a la marca predicha.
5. **Dibujo exclusivamente con OpenCV** (`cv.rectangle`, `cv.putText`, `cv.getTextSize`): caja por vehículo,
   etiqueta de marca y modelo con su confianza, barra de confianza y color según el resultado:
   - 🟩 verde: marca ≥ 0,70 y familia ≥ 0,60 (umbrales usados en producción) y coherentes;
   - 🟧 naranjo: solo una de las dos supera el umbral, o marca y familia no coinciden;
   - 🟥 rojo: ambas bajo el umbral.
6. Funciona con **carpetas de imágenes** (guarda las imágenes anotadas y un `predicciones.csv`) y con **videos**
   (procesa cuadro a cuadro y guarda un `.mp4` anotado).

## Librerías necesarias

- **[Ultralytics](https://pypi.org/project/ultralytics/)**: carga los clasificadores entrenados (`YOLO("...pt")`) y el
  detector YOLOv8s, y ejecuta la inferencia. Instala automáticamente PyTorch y NumPy.
- **[OpenCV](https://pypi.org/project/opencv-python/)** (`opencv-python`): lectura de imágenes y video, recortes y
  **todo el dibujo** (cajas, etiquetas, confianza y barras).
- **NumPy**: manejo de arreglos (se instala con Ultralytics).
- `pathlib`, `argparse`, `csv`: librería estándar de Python.

### Instalación

```shell
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1   |   macOS / Linux:  source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> La primera ejecución descarga automáticamente `yolov8s.pt` (detector COCO, ~22 MB) desde Ultralytics.
> También puede abrirse en Google Colab con el notebook `Avance4_Inferencia.ipynb`.

## Estructura del repositorio

```
├── inferencia.py                 # Pipeline de inferencia (Ultralytics + dibujo con OpenCV)
├── evaluar.py                    # Métricas sobre los datos nuevos (etiqueta real = nombre de carpeta)
├── Avance4_Inferencia.ipynb      # Notebook con la ejecución, resultados y análisis
├── requirements.txt
├── modelos/
│   ├── clasificador_marca.pt     # Avance 3 · 60 marcas
│   └── clasificador_familia.pt   # Avance 3 · 196 familias de modelo
├── imagenes_prueba/              # Datos NUEVOS (no usados en el entrenamiento)
│   ├── modelos_conocidos/        # 24 fotos de 6 modelos que el clasificador conoce
│   ├── originales/               # 63 fotos de 21 modelos del parque chileno (3 por modelo)
│   ├── desafiantes/              # 60 imágenes: 12 fotos x 5 condiciones adversas
│   └── creditos_imagenes.csv     # autor, licencia y URL de cada foto
├── resultados/                   # Imágenes anotadas, predicciones.csv y métricas por conjunto
├── ejemplos/                     # Imágenes de ejemplo para este README
└── herramientas/
    ├── preparar_imagenes_prueba.py   # arma originales/ y genera desafiantes/ con OpenCV
    └── construir_notebook.py        # genera y ejecuta el notebook
```

## Uso

```shell
# carpeta de imágenes -> imágenes anotadas + predicciones.csv
python inferencia.py --fuente imagenes_prueba/modelos_conocidos --salida resultados/modelos_conocidos

# ver los resultados en una ventana (ESC para salir)
python inferencia.py --fuente imagenes_prueba/originales --salida resultados/originales --mostrar

# video
python inferencia.py --fuente mi_video.mp4 --salida resultados/video --mostrar

# métricas
python evaluar.py --predicciones resultados/modelos_conocidos/predicciones.csv
```

## Ejemplos de inferencia

![Acierto: Volkswagen Beetle](ejemplos/acierto_vw_beetle.jpg)
*Acierto con alta confianza: Volkswagen (1,00) · Volkswagen Beetle (0,99).*

![Condición nocturna simulada](ejemplos/noche_veloster.jpg)
*Escena nocturna simulada con varios vehículos y una persona: el principal se reconoce como Hyundai Veloster (0,94).*

![Fallo fuera de vocabulario](ejemplos/fallo_fuera_de_vocabulario_hilux.jpg)
*Toyota Hilux (no está entre las 196 familias): la marca es correcta (0,97), pero el modelo más parecido que conoce
es una Dodge Ram Pickup; el pipeline lo marca en naranjo para revisión.*

## Datos de prueba (nuevos)

### Origen: aprovechamos la investigación del proyecto VIU

En paralelo a esta asignatura participamos en un proyecto de investigación **VIU (FONDEF)** sobre identificación de
vehículos. En ese proyecto investigamos qué modelos de autos son los **más comunes y los más robados en Chile**
(ranking de la Asociación de Aseguradores de Chile, AACH) y recolectamos fotos reales de esos modelos desde
**Wikimedia Commons**, con licencia libre y con patentes y rostros ya difuminados.

Para el Avance 4 **reutilizamos esa información y esas fotos** como datos de prueba, porque cumplen justo lo que pide
la evaluación:

- **Son nuevas**: ninguna se usó para entrenar los modelos del Avance 3 (Stanford Cars + recortes de la cámara del
  campus).
- **Son desafiantes**: muestran los autos que de verdad circulan en Chile, fotografiados en la calle (no en la cámara
  del campus), en ángulos distintos y con otros autos y personas en la escena. Además, varios de esos modelos no
  existen entre las 196 clases del clasificador, lo que permite ver cómo se comporta frente a un auto que no conoce.

Es decir, lo que se evalúa aquí son **los modelos en producción** del Avance 3; del proyecto VIU solo tomamos la
selección de modelos y las fotos. Autor, licencia y enlace de cada foto están en `imagenes_prueba/creditos_imagenes.csv`.

A esas fotos les sumamos fotos nuevas de modelos que el clasificador sí conoce (para tener una referencia con autos de
su vocabulario) y versiones degradadas generadas por nosotros con OpenCV
(`herramientas/preparar_imagenes_prueba.py`):

| Conjunto | Imágenes | Por qué es desafiante |
|---|---|---|
| `modelos_conocidos/` | 24 (6 modelos x 4) | Modelos del vocabulario del clasificador, pero fotografiados en la calle, con otros autos y personas en la escena. |
| `originales/` | 63 (21 modelos x 3) | Modelos más robados y más comunes en Chile (ranking AACH), seleccionados en el proyecto VIU. 9 están en el vocabulario (aprendidos solo con la cámara del campus) y 12 no existen entre las 196 clases. Incluye tomas elevadas. |
| `desafiantes/` | 60 (12 fotos x 5) | Las 12 fotos de `modelos_conocidos` que el modelo clasificó **bien**, degradadas: noche, niebla y lluvia, desenfoque de movimiento, baja resolución (96 px) y oclusión parcial. |

## Análisis de desempeño

### Resultados

| Conjunto | Acierto marca | Acierto familia | Precisión de marca con confianza ≥ 0,70 |
|---|---|---|---|
| Modelos conocidos, fotos nuevas | **54,2 %** | **54,2 %** | 81,2 % (16 de 24 imágenes) |
| Parque chileno, en vocabulario | 7,4 % | 0,0 % | — |
| Parque chileno, fuera de vocabulario | 19,4 % | (no aplica) | — |
| Parque chileno, total | 14,3 % | — | 21,6 % (37 de 63) |

Robustez (las 12 fotos de partida tenían 100 % de acierto):

| Condición | Acierto marca | Acierto familia |
|---|---|---|
| Noche simulada | 91,7 % | 91,7 % |
| Niebla y lluvia | 75,0 % | 83,3 % |
| Desenfoque de movimiento | 75,0 % | 75,0 % |
| Baja resolución (96 px de ancho) | 50,0 % | 25,0 % |
| Oclusión parcial (~40 % del cuadro) | 16,7 % | 16,7 % |

### Aciertos

- **Modelos con diseño distintivo** se reconocen muy bien en fotos nuevas, aunque haya otros autos y personas:
  Hyundai Veloster 4/4, Volkswagen Beetle 3/4, Jeep Wrangler 3/4, Nissan Leaf 3/4 (familia).
- **La confianza es útil en el dominio conocido**: cuando la marca supera 0,70, acierta el 81 % de las veces; por eso
  el sistema solo acepta predicciones sobre los umbrales de producción y marca el resto para revisión.
- **Iluminación**: la noche simulada casi no afecta (91,7 %), ni la lluvia/niebla (75–83 %).
- **El control de coherencia funciona como alarma**: en los conjuntos difíciles, marca y familia dejan de coincidir
  (71 % de incoherencias en el parque chileno vs. 8 % en noche), lo que permite detectar predicciones dudosas sin
  conocer la etiqueta real.
- **La marca generaliza mejor que la familia**: con modelos desconocidos acierta la marca en casos como Suzuki Baleno
  (3/3), Toyota Hilux (2/3) y Nissan NP300 (2/3).

### Fallos y limitaciones

1. **Fuerte cambio de dominio (domain shift)**. Los modelos del parque chileno que el clasificador "conoce"
   (Kia Rio, Chevrolet Sail, Hyundai Accent, Toyota RAV4, Chery Tiggo, etc.) se aprendieron **solo con recortes de la
   cámara del pórtico del campus**: vista elevada, baja resolución y siempre el mismo fondo. En fotos a nivel de calle
   el modelo no los reconoce (7,4 % de marca, 0 % de familia): aprendió el aspecto de esa cámara más que la forma del
   auto. Para que generalice hace falta entrenar con fotos de esos modelos en distintos ángulos y entornos.
2. **Clases fuera del vocabulario**. Con 12 de los 21 modelos chilenos que no existen entre las 196 clases, el
   clasificador está **obligado a elegir una clase conocida** (Hilux → Dodge Ram Pickup, Land Cruiser → Toyota Sequoia,
   L200 → Scion xD). Un 19,4 % de esas respuestas incluso supera el umbral de 0,60, es decir, son errores "seguros".
   Un clasificador cerrado no puede decir "no lo conozco": se necesita un rechazo por confianza o un modelo de
   conjunto abierto.
3. **Confianza mal calibrada fuera del dominio**: en el parque chileno, de las predicciones de marca con confianza
   ≥ 0,70 solo el 21,6 % es correcta (vs. 81,2 % en el dominio conocido). La confianza por sí sola no basta.
4. **Generaciones distintas del mismo modelo**: Stanford Cars solo tiene modelos de 2012 o anteriores (ej. Toyota
   Camry XV50, 0/4: lo confunde con Chrysler Town and Country) y los modelos actuales cambiaron de diseño.
5. **Oclusión y baja resolución** son las condiciones más dañinas: con el ~40 % del auto tapado cae a 16,7 %, y con
   96 px de ancho la familia baja a 25 %, porque desaparecen los detalles finos (parrilla, faros, logo) que distinguen
   modelos parecidos. Es relevante para cámaras de vigilancia lejanas.
6. **Dependencia del detector**: si YOLOv8s no encuentra el vehículo (muy pequeño o cortado), se clasifica la imagen
   completa, con más fondo y peor resultado. Los autos secundarios parcialmente fuera del cuadro también se
   clasifican mal (se muestran con etiqueta corta y en naranjo/rojo).

### Conclusión

Sobre modelos de su vocabulario con fotos similares a las de entrenamiento, el pipeline funciona bien y es robusto a
la iluminación, la lluvia y el desenfoque moderado. Sus límites aparecen con el **cambio de dominio** (cámara del campus
vs. fotos de calle), los **modelos fuera de vocabulario** y la **oclusión o baja resolución**. Las mejoras propuestas
son: agregar fotos variadas de los modelos chilenos al entrenamiento (justamente el dataset que se está construyendo
en el proyecto VIU), incorporar un umbral de rechazo
("modelo desconocido") y entrenar con aumentos de oclusión y baja resolución.
