"""
Evaluación cuantitativa de las predicciones sobre los datos nuevos.

La etiqueta real se toma del nombre de la carpeta (<Marca>_<Modelo>). Se separan dos casos:
  - modelos DENTRO del vocabulario del clasificador de familia (existen entre sus 196 clases):
    se mide acierto de marca y de familia;
  - modelos FUERA del vocabulario (no estaban en el entrenamiento): solo se puede acertar la marca;
    se analiza qué familia "parecida" elige el modelo y con qué confianza.

Uso:  python evaluar.py --predicciones resultados/originales/predicciones.csv
"""
import argparse, csv
from collections import Counter, defaultdict
from pathlib import Path

MARCA = {"Toyota": "Toyota", "Mitsubishi": "Mitsubishi", "Chevrolet": "Chevrolet", "Ford": "Ford", "Suzuki": "Suzuki",
         "Kia": "Kia", "Peugeot": "Peugeot", "JAC": "Jac", "Hyundai": "Hyundai", "Nissan": "Nissan", "Chery": "Chery", "MG": "Mg",
         "Jeep": "Jeep", "Tesla": "Tesla", "Volkswagen": "Volkswagen"}
# familias aceptadas como correctas (el clasificador tiene clases por generación para algunos modelos)
FAMILIA_OK = {
    "Toyota_RAV4": {"Toyota Rav4", "Toyota Rav"}, "Chevrolet_Groove": {"Chevrolet Groove"}, "Chevrolet_Sail": {"Chevrolet Sail"},
    "Kia_Morning": {"Kia Morning"}, "Kia_Rio": {"Kia Rio"}, "Hyundai_Accent": {"Hyundai Accent", "Hyundai Accent Rb"},
    "Hyundai_Tucson": {"Hyundai Tucson", "Hyundai Tucson Tl"}, "Suzuki_Swift": {"Suzuki Swift", "Suzuki Swift Isg"},
    "Chery_Tiggo": {"Chery Tiggo"},
    # modelos del vocabulario original de Stanford Cars (fotos nuevas de Wikimedia, no usadas en el entrenamiento)
    "Toyota_Camry": {"Toyota Camry"}, "Jeep_Wrangler": {"Jeep Wrangler"}, "Hyundai_Veloster": {"Hyundai Veloster"},
    "Nissan_Leaf": {"Nissan Leaf"}, "Tesla_Model_S": {"Tesla Model S"}, "Volkswagen_Beetle": {"Volkswagen Beetle"},
}


def etiqueta_real(ruta):
    p = Path(ruta)
    carpeta = p.parts[-2] if p.parts[-2].split("_")[0] in MARCA else p.name.split("__")[0]
    return carpeta, MARCA[carpeta.split("_")[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicciones", required=True)
    ap.add_argument("--salida", default=None)
    a = ap.parse_args()
    filas = list(csv.DictReader(open(a.predicciones, encoding="utf-8")))
    res = []
    for r in filas:
        carpeta, marca = etiqueta_real(r["imagen"])
        dentro = carpeta in FAMILIA_OK
        res.append({**r, "carpeta": carpeta, "marca_real": marca, "en_vocabulario": dentro,
                    "acierto_marca": r["marca_pred"].replace(" ", "_") == marca,
                    "acierto_familia": (r["familia_pred"] in FAMILIA_OK[carpeta]) if dentro else None,
                    "conf_marca": float(r["conf_marca"]), "conf_familia": float(r["conf_familia"])})
    dentro = [x for x in res if x["en_vocabulario"]]
    fuera = [x for x in res if not x["en_vocabulario"]]
    pct = lambda n, d: f"{100 * n / d:.1f} %" if d else "—"
    print(f"Imágenes: {len(res)}  |  modelos en vocabulario: {len(dentro)}  |  fuera de vocabulario: {len(fuera)}")
    print(f"Acierto de MARCA (todas): {pct(sum(x['acierto_marca'] for x in res), len(res))}")
    print(f"Acierto de MARCA (en vocabulario): {pct(sum(x['acierto_marca'] for x in dentro), len(dentro))}")
    print(f"Acierto de MARCA (fuera de vocabulario): {pct(sum(x['acierto_marca'] for x in fuera), len(fuera))}")
    print(f"Acierto de FAMILIA (en vocabulario): {pct(sum(bool(x['acierto_familia']) for x in dentro), len(dentro))}")
    alta = [x for x in res if x["conf_marca"] >= 0.70]
    print(f"Predicciones de marca con conf >= 0,70: {len(alta)} ({pct(len(alta), len(res))}), de ellas correctas {pct(sum(x['acierto_marca'] for x in alta), len(alta))}")
    if fuera:
        cf = [x["conf_familia"] for x in fuera]
        print(f"Fuera de vocabulario: confianza media de familia {sum(cf) / len(cf):.2f}; "
              f"{pct(sum(c >= 0.60 for c in cf), len(cf))} supera el umbral 0,60 (falsos positivos 'seguros')")
    print(f"Marca y familia incoherentes: {pct(sum(x['coherente'] == 'False' for x in res), len(res))}")
    print("\nPor modelo (aciertos marca / familia):")
    g = defaultdict(list)
    for x in res:
        g[x["carpeta"]].append(x)
    tabla = []
    for c, xs in sorted(g.items()):
        fam = Counter(x["familia_pred"] for x in xs).most_common(1)[0][0]
        fila = {"modelo_real": c.replace("_", " "), "n": len(xs), "en_vocabulario": "sí" if c in FAMILIA_OK else "no",
                "acierto_marca": f"{sum(x['acierto_marca'] for x in xs)}/{len(xs)}",
                "acierto_familia": f"{sum(bool(x['acierto_familia']) for x in xs)}/{len(xs)}" if c in FAMILIA_OK else "—",
                "familia_mas_predicha": fam}
        tabla.append(fila)
        print(f"  {fila['modelo_real']:<22} n={len(xs):<3} vocab={fila['en_vocabulario']:<3} marca {fila['acierto_marca']:<6} "
              f"familia {fila['acierto_familia']:<6} -> {fam}")
    if a.salida:
        with open(a.salida, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(tabla[0].keys())); w.writeheader(); w.writerows(tabla)


if __name__ == "__main__":
    main()
