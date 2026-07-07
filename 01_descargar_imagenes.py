import argparse
import os
import time
from pathlib import Path
from icrawler.builtin import BingImageCrawler

CLASES_CONSULTAS = {
    "palta_buena": [
        "palta hass fresca entera buen estado",
        "fresh hass avocado whole good quality",
        "ripe avocado healthy whole fruit"
    ],
    "palta_mala": [
        "palta podrida manchas negras",
        "rotten avocado mold black spots",
        "bad avocado bruised spoiled"
    ],
    "mango_bueno": [
        "mango fresco entero buen estado",
        "fresh mango whole good quality",
        "ripe mango healthy whole fruit"
    ],
    "mango_malo": [
        "mango podrido manchas negras",
        "rotten mango spoiled black spots",
        "bad mango bruised mold"
    ],
    "jengibre_bueno": [
        "jengibre fresco raiz buen estado",
        "fresh ginger root good quality",
        "healthy ginger rhizome"
    ],
    "jengibre_malo": [
        "jengibre podrido moho",
        "rotten ginger root mold",
        "bad ginger spoiled"
    ],
    "curcuma_buena": [
        "curcuma fresca raiz buen estado",
        "fresh turmeric root good quality",
        "healthy turmeric rhizome"
    ],
    "curcuma_mala": [
        "curcuma podrida moho",
        "rotten turmeric root mold",
        "bad turmeric spoiled"
    ],
    "no_reconocido": [
        "mandarina fruta",
        "naranja fruta",
        "manzana fruta",
        "platano fruta",
        "limon fruta",
        "tomate",
        "botella plastico mesa",
        "mano sosteniendo objeto",
        "mesa vacia",
        "fondo vacio"
    ]
}

def descargar_clase(nombre_clase: str, consultas: list[str], por_consulta: int, salida: Path):
    carpeta = salida / nombre_clase
    carpeta.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Descargando clase: {nombre_clase} ===")

    for idx, consulta in enumerate(consultas, start=1):
        carpeta_consulta = carpeta / f"consulta_{idx}"
        carpeta_consulta.mkdir(parents=True, exist_ok=True)

        print(f"Buscando: {consulta}")

        crawler = BingImageCrawler(
            storage={"root_dir": str(carpeta_consulta)}
        )

        try:
            crawler.crawl(
                keyword=consulta,
                max_num=por_consulta,
                min_size=(160, 160),
                file_idx_offset="auto"
            )
        except Exception as e:
            print(f"Error con consulta '{consulta}': {e}")

        time.sleep(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--por-consulta", type=int, default=35)
    parser.add_argument("--salida", type=str, default="dataset_raw")
    args = parser.parse_args()

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    for clase, consultas in CLASES_CONSULTAS.items():
        descargar_clase(clase, consultas, args.por_consulta, salida)

    print("\nListo. Revisa manualmente dataset_raw y elimina imágenes incorrectas.")
    print("Luego ejecuta: python 02_entrenar_modelo.py --epochs 25")

if __name__ == "__main__":
    main()
