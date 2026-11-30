"""
Pipeline de inferencia: clasificación de MARCA y FAMILIA DE MODELO de vehículos
(Taller de Introducción a Visión por Computadora · Avance 4).

Modelos entrenados en el Avance 3 (Ultralytics YOLO26n-cls):
  - modelos/clasificador_marca.pt    -> 60 marcas
  - modelos/clasificador_familia.pt  -> 196 familias de modelo

Como los clasificadores asignan UNA etiqueta a una imagen completa, primero se ubica cada vehículo
con un detector preentrenado de Ultralytics (YOLOv8s, COCO: car / bus / truck). Cada vehículo se
recorta con un margen del 8 % y se clasifica con los dos modelos del Avance 3. Todo el dibujo
(cajas, etiquetas, confianza y barras de confianza) se hace exclusivamente con OpenCV.

Uso:
  python inferencia.py --fuente imagenes_prueba/originales --salida resultados/originales
  python inferencia.py --fuente video.mp4 --salida resultados/video --mostrar
"""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
MODELO_MARCA = BASE / "modelos" / "clasificador_marca.pt"
MODELO_FAMILIA = BASE / "modelos" / "clasificador_familia.pt"
DETECTOR = "yolov8s.pt"            # preentrenado COCO; Ultralytics lo descarga la primera vez
CLASES_VEHICULO = [2, 5, 7]         # car, bus, truck (COCO)

# Umbrales: los mismos que usa el sistema en producción para aceptar una predicción.
UMBRAL_MARCA = 0.70
UMBRAL_FAMILIA = 0.60
PADDING = 0.08

VERDE, NARANJO, ROJO, BLANCO, NEGRO = (60, 180, 75), (0, 140, 255), (40, 40, 220), (255, 255, 255), (20, 20, 20)
EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXT_VID = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class ClasificadorVehiculos:
    def __init__(self, conf_det=0.40, dispositivo=None):
        if not MODELO_MARCA.exists() or not MODELO_FAMILIA.exists():
            raise FileNotFoundError("No se encontraron los modelos del Avance 3 en la carpeta modelos/")
        self.marca = YOLO(str(MODELO_MARCA))
        self.familia = YOLO(str(MODELO_FAMILIA))
        self.detector = YOLO(DETECTOR)
        self.conf_det = conf_det
        self.disp = dispositivo

    @staticmethod
    def _limpiar(nombre):
        return nombre.replace("_", " ")

    def _clasificar(self, modelo, recorte, k=3):
        r = modelo.predict(recorte, verbose=False, device=self.disp)[0]
        p = r.probs
        top = [(self._limpiar(modelo.names[int(i)]), float(p.data[int(i)])) for i in p.top5[:k]]
        return top

    def predecir(self, imagen_bgr):
        """Devuelve una lista de vehículos con su caja, marca y familia (top-3 de cada una)."""
        h, w = imagen_bgr.shape[:2]
        det = self.detector.predict(imagen_bgr, classes=CLASES_VEHICULO, conf=self.conf_det, verbose=False, device=self.disp)[0]
        cajas = det.boxes.xyxy.cpu().numpy().astype(int) if det.boxes is not None else np.zeros((0, 4), int)
        conf_det = det.boxes.conf.cpu().numpy() if det.boxes is not None else np.zeros(0)
        # se descartan vehículos muy pequeños (< 2 % del cuadro): el clasificador no tiene detalle suficiente
        candidatos = [(c, s) for c, s in zip(cajas, conf_det) if (c[2] - c[0]) * (c[3] - c[1]) >= 0.02 * w * h]
        sin_detector = False
        if not candidatos:  # el detector no encontró autos: se clasifica la imagen completa
            candidatos = [(np.array([0, 0, w, h]), 0.0)]
            sin_detector = True
        salida = []
        for (x1, y1, x2, y2), s in candidatos:
            px, py = int(PADDING * (x2 - x1)), int(PADDING * (y2 - y1))
            cx1, cy1, cx2, cy2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
            recorte = imagen_bgr[cy1:cy2, cx1:cx2]
            marca = self._clasificar(self.marca, recorte)
            familia = self._clasificar(self.familia, recorte)
            # coherencia: la familia predicha debería empezar por la marca predicha
            coherente = familia[0][0].lower().startswith(marca[0][0].split(" ")[0].lower())
            salida.append({"caja": (int(x1), int(y1), int(x2), int(y2)), "conf_det": float(s), "sin_detector": sin_detector,
                           "marca": marca, "familia": familia, "coherente": coherente,
                           "area": (x2 - x1) * (y2 - y1) / (w * h)})
        salida.sort(key=lambda v: v["area"], reverse=True)
        return salida


# ------------------------------------------------------------------ dibujo (solo OpenCV)
def _texto(img, txt, org, escala, color_fondo, color_txt=BLANCO, grosor=1):
    (tw, th), base = cv.getTextSize(txt, cv.FONT_HERSHEY_SIMPLEX, escala, grosor)
    x, y = org
    cv.rectangle(img, (x, y - th - base - 4), (x + tw + 8, y + 2), color_fondo, cv.FILLED)
    cv.putText(img, txt, (x + 4, y - base), cv.FONT_HERSHEY_SIMPLEX, escala, color_txt, grosor, cv.LINE_AA)
    return th + base + 6


def _barra(img, x, y, ancho, valor, color):
    cv.rectangle(img, (x, y), (x + ancho, y + 6), (200, 200, 200), cv.FILLED)
    cv.rectangle(img, (x, y), (x + int(ancho * valor), y + 6), color, cv.FILLED)


def _color(v):
    ok_m, ok_f = v["marca"][0][1] >= UMBRAL_MARCA, v["familia"][0][1] >= UMBRAL_FAMILIA
    if ok_m and ok_f and v["coherente"]:
        return VERDE
    return NARANJO if (ok_m or ok_f) else ROJO


def dibujar(imagen_bgr, vehiculos, solo_principal=False):
    """Dibuja con OpenCV: caja por vehículo, etiqueta completa para el principal (el más grande)
    y etiqueta corta para los secundarios. Verde = confianza alta y coherente; naranjo = revisar; rojo = baja."""
    img = imagen_bgr.copy()
    h, w = img.shape[:2]
    escala = max(0.45, min(1.0, w / 1100))
    paso = int(30 * escala) + 6
    lista = vehiculos[:1] if solo_principal else vehiculos
    # secundarios primero (quedan debajo), principal al final
    for v in reversed(lista[1:]):
        if v["area"] < 0.06:
            continue
        x1, y1, x2, y2 = v["caja"]
        c = _color(v)
        cv.rectangle(img, (x1, y1), (x2, y2), c, 2)
        (m, pm), (f, pf) = v["marca"][0], v["familia"][0]
        _texto(img, f"{f} {pf:.2f}", (x1 + 2, min(h - 4, max(paso, y1 + paso))), escala * 0.75, c)
    if not lista:
        return img
    v = lista[0]
    x1, y1, x2, y2 = v["caja"]
    c = _color(v)
    (m, pm), (f, pf) = v["marca"][0], v["familia"][0]
    if not v["sin_detector"]:
        cv.rectangle(img, (x1, y1), (x2, y2), c, max(3, int(3 * escala)))
    lineas = [(f"Marca: {m}  {pm:.2f}", pm, pm >= UMBRAL_MARCA), (f"Modelo: {f}  {pf:.2f}", pf, pf >= UMBRAL_FAMILIA)]
    if not v["coherente"]:
        lineas.append(("Revisar: marca y modelo no coinciden", None, False))
    elif c != VERDE:
        lineas.append(("Baja confianza", None, False))
    alto_bloque = paso * len(lineas) + 4
    # el bloque va sobre la caja si cabe; si no, dentro de la caja (arriba)
    y = y1 - alto_bloque + paso if y1 - alto_bloque > 0 and not v["sin_detector"] else y1 + paso
    x = min(max(2, x1), max(2, w - 10))
    for txt, val, ok in lineas:
        _texto(img, txt, (x, y), escala, c if val is not None else NEGRO)
        if val is not None:
            (tw, _), _ = cv.getTextSize(txt, cv.FONT_HERSHEY_SIMPLEX, escala, 1)
            _barra(img, x, y + 3, tw + 8, val, VERDE if ok else NARANJO)
        y += paso
    leyenda = "Verde: confianza alta y coherente | Naranjo: revisar | Rojo: baja confianza"
    e2 = max(0.38, escala * 0.55)
    cv.putText(img, leyenda, (8, h - 10), cv.FONT_HERSHEY_SIMPLEX, e2, NEGRO, 3, cv.LINE_AA)
    cv.putText(img, leyenda, (8, h - 10), cv.FONT_HERSHEY_SIMPLEX, e2, BLANCO, 1, cv.LINE_AA)
    return img


# ------------------------------------------------------------------ ejecución
def procesar_imagenes(clf, carpeta, salida, mostrar=False):
    rutas = sorted(p for p in Path(carpeta).rglob("*") if p.suffix.lower() in EXT_IMG)
    filas = []
    for p in rutas:
        img = cv.imread(str(p))
        if img is None:
            continue
        veh = clf.predecir(img)
        out = dibujar(img, veh)
        destino = Path(salida) / p.relative_to(carpeta)
        destino.parent.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(destino), out)
        v = veh[0]
        filas.append({"imagen": str(p.relative_to(carpeta)).replace("\\", "/"), "n_vehiculos": 0 if v["sin_detector"] else len(veh),
                      "marca_pred": v["marca"][0][0], "conf_marca": round(v["marca"][0][1], 4),
                      "familia_pred": v["familia"][0][0], "conf_familia": round(v["familia"][0][1], 4),
                      "top3_marca": " | ".join(f"{a} {b:.2f}" for a, b in v["marca"]),
                      "top3_familia": " | ".join(f"{a} {b:.2f}" for a, b in v["familia"]),
                      "coherente": v["coherente"], "sin_detector": v["sin_detector"]})
        if mostrar:
            cv.imshow("Inferencia", out)
            if cv.waitKey(0) == 27:
                break
    if mostrar:
        cv.destroyAllWindows()
    return filas


def procesar_video(clf, ruta, salida, mostrar=False, cada=3):
    cap = cv.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {ruta}")
    fps = cap.get(cv.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    Path(salida).mkdir(parents=True, exist_ok=True)
    out = cv.VideoWriter(str(Path(salida) / (Path(ruta).stem + "_inferencia.mp4")), cv.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n, veh = 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % cada == 0:          # se clasifica 1 de cada `cada` cuadros y se reutiliza el resultado
            veh = clf.predecir(frame)
        dib = dibujar(frame, veh)
        out.write(dib)
        if mostrar:
            cv.imshow("Inferencia", dib)
            if cv.waitKey(1) == 27:
                break
        n += 1
    cap.release(); out.release()
    if mostrar:
        cv.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuente", required=True, help="carpeta de imágenes o archivo de video")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--mostrar", action="store_true", help="abre una ventana con cada resultado (ESC para salir)")
    a = ap.parse_args()
    clf = ClasificadorVehiculos()
    fuente = Path(a.fuente)
    if fuente.is_file() and fuente.suffix.lower() in EXT_VID:
        procesar_video(clf, fuente, a.salida, a.mostrar)
    else:
        import csv
        filas = procesar_imagenes(clf, fuente, a.salida, a.mostrar)
        if filas:
            Path(a.salida).mkdir(parents=True, exist_ok=True)
            with open(Path(a.salida) / "predicciones.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(filas[0].keys())); wr.writeheader(); wr.writerows(filas)
        print(f"{len(filas)} imágenes procesadas -> {a.salida}")


if __name__ == "__main__":
    main()
