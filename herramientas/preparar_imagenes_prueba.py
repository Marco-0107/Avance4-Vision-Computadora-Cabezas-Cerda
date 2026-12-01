"""
Arma el conjunto de imágenes de prueba (datos NUEVOS, no usados en el entrenamiento del Avance 3).

- originales/: se reutilizan fotos recolectadas en el proyecto de investigación VIU (FONDEF), en el que
  participamos en paralelo: fotos reales de Wikimedia Commons (licencias libres, patentes y rostros
  difuminados) de 21 modelos del parque chileno (más comunes y más robados según la AACH),
  3 por modelo, priorizando tomas elevadas, nocturnas y ángulos poco comunes. Incluye modelos que el
  clasificador conoce y modelos que NO están entre sus 196 clases (para ver cómo se comporta fuera de
  su vocabulario).
- desafiantes/: versiones degradadas de las 12 fotos de modelos conocidos bien clasificadas, que simulan condiciones de una
  cámara de pórtico: noche, niebla/lluvia, desenfoque de movimiento, baja resolución y oclusión parcial.
"""
import csv, random, shutil
from pathlib import Path

import cv2 as cv
import numpy as np

# carpeta local con el dataset recolectado en el proyecto VIU (no incluido en este repositorio)
ORIGEN = Path(r"C:\Users\Marcuu\Desktop\VIAS_Entregas\Tarea_3_Dataset_Chile")
DEST = Path(__file__).resolve().parent.parent / "imagenes_prueba"
random.seed(42)

cred = list(csv.DictReader(open(ORIGEN / "creditos_imagenes.csv", encoding="utf-8")))
por_modelo = {}
for r in cred:
    por_modelo.setdefault(r["carpeta"], []).append(r)

elegidas = []
for carpeta, filas in sorted(por_modelo.items()):
    prioridad = sorted(filas, key=lambda r: (r["perspectiva"] != "elevada_cctv", r["iluminacion_clip"] != "noche",
                                             r["angulo_clip"] in ("tres_cuartos_delantero",), random.random()))
    vistos, sel = set(), []
    for r in prioridad:  # variedad de ángulos
        if r["angulo_clip"] in vistos and len(prioridad) > 3:
            continue
        vistos.add(r["angulo_clip"]); sel.append(r)
        if len(sel) == 3:
            break
    elegidas += sel

if DEST.exists() and "--desafiantes" not in __import__("sys").argv:
    shutil.rmtree(DEST)
creditos = []
for r in elegidas:
    src = ORIGEN / r["ruta_imagen"]
    dst = DEST / "originales" / r["carpeta"] / Path(r["ruta_imagen"]).name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst)
    creditos.append({"imagen": str(dst.relative_to(DEST)).replace("\\", "/"), "autor": r["autor"], "licencia": r["licencia"],
                     "fuente": r["pagina_commons"], "perspectiva": r["perspectiva"], "angulo": r["angulo_clip"]})


# ---------------- degradaciones
def noche(im):
    x = (im.astype(np.float32) / 255) ** 2.4 * 0.55
    x[..., 0] *= 1.25  # tono azulado
    x += np.random.normal(0, 0.035, x.shape)
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def niebla(im):
    h, w = im.shape[:2]
    gris = np.full_like(im, 205)
    m = cv.addWeighted(im, 0.45, gris, 0.55, 0)
    for _ in range(400):  # gotas de lluvia
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        cv.line(m, (x, y), (x + 3, y + 14), (225, 225, 225), 1, cv.LINE_AA)
    return m


def movimiento(im):
    k = np.zeros((25, 25), np.float32); k[12, :] = 1 / 25
    return cv.filter2D(im, -1, k)


def baja_resolucion(im):
    h, w = im.shape[:2]
    p = cv.resize(im, (96, int(96 * h / w)), interpolation=cv.INTER_AREA)
    return cv.resize(p, (w, h), interpolation=cv.INTER_NEAREST)


def oclusion(im):
    h, w = im.shape[:2]
    m = im.copy()
    cv.rectangle(m, (int(w * 0.30), int(h * 0.30)), (int(w * 0.70), int(h * 0.85)), (40, 40, 40), cv.FILLED)
    return m


if __name__ == "__main__" and "--desafiantes" in __import__("sys").argv:
    # Se degradan fotos de modelos_conocidos que el modelo clasificó BIEN (marca y familia), para medir
    # cuánto empeora bajo condiciones adversas. Requiere haber corrido inferencia.py sobre modelos_conocidos.
    pred = list(csv.DictReader(open(DEST.parent / "resultados" / "modelos_conocidos" / "predicciones.csv", encoding="utf-8")))
    ok = {"Toyota_Camry": "Toyota Camry", "Jeep_Wrangler": "Jeep Wrangler", "Hyundai_Veloster": "Hyundai Veloster",
          "Nissan_Leaf": "Nissan Leaf", "Tesla_Model_S": "Tesla Model S", "Volkswagen_Beetle": "Volkswagen Beetle"}
    base = [p for p in pred if p["familia_pred"] == ok[p["imagen"].split("/")[0]] and ok[p["imagen"].split("/")[0]].startswith(p["marca_pred"])]
    creditos = [r for r in csv.DictReader(open(DEST / "creditos_imagenes.csv", encoding="utf-8")) if not r["imagen"].startswith("desafiantes/")]
    cmap = {r["imagen"]: r for r in creditos}
    if (DEST / "desafiantes").exists():
        shutil.rmtree(DEST / "desafiantes")
    for nombre, fn in [("noche", noche), ("niebla_lluvia", niebla), ("desenfoque_movimiento", movimiento),
                       ("baja_resolucion", baja_resolucion), ("oclusion_parcial", oclusion)]:
        for p in base:
            carpeta, archivo = p["imagen"].split("/")
            im = cv.imread(str(DEST / "modelos_conocidos" / carpeta / archivo))
            dst = DEST / "desafiantes" / nombre / f"{carpeta}__{archivo}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv.imwrite(str(dst), fn(im), [cv.IMWRITE_JPEG_QUALITY, 92])
            c = cmap.get(f"modelos_conocidos/{carpeta}/{archivo}", {})
            creditos.append({"imagen": dst.relative_to(DEST).as_posix(), "autor": c.get("autor", ""), "licencia": c.get("licencia", ""),
                             "fuente": c.get("fuente", ""), "perspectiva": f"degradada ({nombre})", "angulo": c.get("angulo", "")})
    with open(DEST / "creditos_imagenes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(creditos[0].keys())); w.writeheader(); w.writerows(creditos)
    print(len(base), "fotos base x 5 condiciones")
    raise SystemExit

with open(DEST / "creditos_imagenes.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(creditos[0].keys())); w.writeheader(); w.writerows(creditos)
print(len(elegidas), "originales;", len(creditos) - len(elegidas), "desafiantes")
