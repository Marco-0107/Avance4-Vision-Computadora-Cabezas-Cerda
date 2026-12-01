"""Genera y ejecuta Avance4_Inferencia.ipynb (mismo código que inferencia.py / evaluar.py)."""
import re
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

BASE = Path(__file__).resolve().parent.parent
readme = (BASE / "README.md").read_text(encoding="utf-8")
analisis = readme[readme.index("## Análisis de desempeño"):]
datos = readme[readme.index("## Datos de prueba (nuevos)"):readme.index("## Análisis de desempeño")].strip()

nb = nbf.v4.new_notebook()
c = nb.cells
c.append(nbf.v4.new_markdown_cell("""# Avance 4 · Pipeline de inferencia: marca y familia de modelo de vehículos

**Taller de Introducción a Visión por Computadora · UBB** — Marco Cerda · Brian Cabezas

Se cargan los dos clasificadores entrenados en el **Avance 3** (YOLO26n-cls: 60 marcas y 196 familias de modelo),
se ubica cada vehículo con YOLOv8s (COCO), se clasifica su recorte y se dibujan cajas, etiquetas y confianza
**exclusivamente con OpenCV**. Luego se evalúa el desempeño sobre imágenes nuevas y desafiantes.

> En Google Colab: subir la carpeta del repositorio (o clonarlo con `git clone`) y ejecutar las celdas en orden."""))
c.append(nbf.v4.new_code_cell("# !pip install -q ultralytics opencv-python   # descomentar en Colab\n"
                               "import sys, csv\nfrom pathlib import Path\nfrom IPython.display import Image, display\n"
                               "sys.path.insert(0, '.')\nfrom inferencia import ClasificadorVehiculos, procesar_imagenes, dibujar"))
c.append(nbf.v4.new_markdown_cell("## 1. Carga de los modelos entrenados (Avance 3)"))
c.append(nbf.v4.new_code_cell("clf = ClasificadorVehiculos()\n"
                               "print('Marcas:', len(clf.marca.names), '| Familias:', len(clf.familia.names))\n"
                               "print('Ejemplo de clases de familia:', list(clf.familia.names.values())[:8])"))
c.append(nbf.v4.new_markdown_cell(datos))
c.append(nbf.v4.new_markdown_cell("## 2. Inferencia sobre los tres conjuntos de prueba\n"
                                  "Cada imagen anotada se guarda en `resultados/` junto con un `predicciones.csv`."))
c.append(nbf.v4.new_code_cell("for conjunto in ['modelos_conocidos', 'originales', 'desafiantes']:\n"
                               "    filas = procesar_imagenes(clf, Path('imagenes_prueba') / conjunto, Path('resultados') / conjunto)\n"
                               "    with open(Path('resultados') / conjunto / 'predicciones.csv', 'w', newline='', encoding='utf-8') as f:\n"
                               "        w = csv.DictWriter(f, fieldnames=list(filas[0].keys())); w.writeheader(); w.writerows(filas)\n"
                               "    print(f'{conjunto}: {len(filas)} imágenes procesadas')"))
c.append(nbf.v4.new_markdown_cell("## 3. Ejemplos de resultados (dibujados con OpenCV)"))
for f, txt in [("resultados/modelos_conocidos/Volkswagen_Beetle/wikimedia__calle__0001.jpg", "Acierto con alta confianza"),
               ("resultados/modelos_conocidos/Hyundai_Veloster/wikimedia__calle__0001.jpg", "Escena con varios autos y una persona"),
               ("resultados/desafiantes/noche/Hyundai_Veloster__wikimedia__calle__0001.jpg", "Misma foto con noche simulada"),
               ("resultados/desafiantes/oclusion_parcial/Hyundai_Veloster__wikimedia__calle__0001.jpg", "Misma foto con oclusión parcial: falla"),
               ("resultados/originales/Toyota_Hilux/wikimedia__calle__0003.jpg", "Modelo fuera de vocabulario (Toyota Hilux)"),
               ("resultados/originales/Kia_Rio/wikimedia__calle__0032.jpg", "Cambio de dominio: Kia Rio aprendido solo con la cámara del campus")]:
    c.append(nbf.v4.new_code_cell(f"print('{txt}')\ndisplay(Image(filename='{f}', width=720))"))
c.append(nbf.v4.new_markdown_cell("## 4. Métricas sobre los datos nuevos"))
c.append(nbf.v4.new_code_cell("!python evaluar.py --predicciones resultados/modelos_conocidos/predicciones.csv"))
c.append(nbf.v4.new_code_cell("!python evaluar.py --predicciones resultados/originales/predicciones.csv"))
c.append(nbf.v4.new_code_cell("import subprocess\n"
                               "lineas = open('resultados/desafiantes/predicciones.csv', encoding='utf-8').read().splitlines()\n"
                               "for t in ['noche', 'niebla_lluvia', 'desenfoque_movimiento', 'baja_resolucion', 'oclusion_parcial']:\n"
                               "    p = Path(f'resultados/desafiantes/predicciones_{t}.csv')\n"
                               "    p.write_text('\\n'.join([lineas[0]] + [l for l in lineas[1:] if l.startswith(t + '/')]), encoding='utf-8')\n"
                               "    out = subprocess.run([sys.executable, 'evaluar.py', '--predicciones', str(p)], capture_output=True, text=True).stdout\n"
                               "    print(f'== {t}'); print('\\n'.join(out.splitlines()[1:5]))"))
c.append(nbf.v4.new_markdown_cell(analisis.replace("## Análisis de desempeño", "## 5. Análisis crítico del desempeño")))
nbf.write(nb, BASE / "Avance4_Inferencia.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(BASE)}}).execute()
nbf.write(nb, BASE / "Avance4_Inferencia.ipynb")
print("ok")
