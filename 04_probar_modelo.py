import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224

def preparar_imagen(path):
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img)
    arr = np.expand_dims(arr, axis=0)
    return arr

def decidir(label, score, min_conf=0.72):
    if score < min_conf:
        return "NO_RECONOCIDO"

    if label == "no_reconocido":
        return "NO_RECONOCIDO"

    if label.endswith("_mala") or label.endswith("_malo"):
        return "RECHAZADO"

    if label.endswith("_buena") or label.endswith("_bueno"):
        return "APROBADO"

    return "REVISAR"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagen", required=True, help="Ruta de imagen para probar")
    parser.add_argument("--modelo", default="", help="Opcional: ruta del modelo .keras o .h5")
    parser.add_argument("--metadata", default="modelo_entrenado/metadata.json")
    parser.add_argument("--conf", type=float, default=0.72)
    args = parser.parse_args()

    if args.modelo:
        model_path = Path(args.modelo)
    else:
        keras_path = Path("modelo_entrenado/agro_model.keras")
        h5_path = Path("modelo_entrenado/agro_model.h5")
        model_path = keras_path if keras_path.exists() else h5_path

    if not model_path.exists():
        raise FileNotFoundError("No existe el modelo. Ejecuta primero 02_entrenar_modelo.py")

    model = tf.keras.models.load_model(model_path)

    with open(args.metadata, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    labels = metadata["labels"]
    img = preparar_imagen(args.imagen)
    pred = model.predict(img, verbose=0)[0]

    ranking = sorted(
        [(labels[i], float(pred[i])) for i in range(len(labels))],
        key=lambda x: x[1],
        reverse=True
    )

    top_label, top_score = ranking[0]
    decision = decidir(top_label, top_score, args.conf)

    print("\nResultado:")
    print(f"Clase principal: {top_label}")
    print(f"Confianza: {top_score:.2%}")
    print(f"Decisión app: {decision}")

    print("\nTop 5:")
    for label, score in ranking[:5]:
        print(f"{label}: {score:.2%}")

if __name__ == "__main__":
    main()
