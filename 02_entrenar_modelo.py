import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif")

def contar_imagenes(dataset_dir: Path):
    conteo = {}
    for carpeta in sorted(dataset_dir.iterdir()):
        if carpeta.is_dir():
            total = 0
            for ext in EXTS:
                total += len(list(carpeta.rglob(ext)))
            conteo[carpeta.name] = total
    return conteo

def calcular_class_weights(class_names, conteo):
    total = sum(conteo.get(c, 0) for c in class_names)
    num_classes = len(class_names)

    class_weights = {}
    for idx, clase in enumerate(class_names):
        n = conteo.get(clase, 1)
        if n <= 0:
            n = 1
        class_weights[idx] = float(total / (num_classes * n))

    return class_weights

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="dataset_raw")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--salida", type=str, default="modelo_entrenado")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    output_dir = Path(args.salida)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta {dataset_dir}")

    conteo = contar_imagenes(dataset_dir)
    print("Conteo por clase:")
    for clase, total in conteo.items():
        print(f"  {clase}: {total}")

    clases_con_pocas = [c for c, n in conteo.items() if n < 50]
    if clases_con_pocas:
        print("\nADVERTENCIA: estas clases tienen pocas imágenes:", clases_con_pocas)
        print("Para demo puede correr, pero lo ideal es 80+ imágenes limpias por clase.")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    print("\nClases detectadas:")
    for i, name in enumerate(class_names):
        print(i, name)

    class_weights = calcular_class_weights(class_names, conteo)

    print("\nPesos por clase:")
    for i, w in class_weights.items():
        print(f"  {i} {class_names[i]}: {w:.3f}")

    AUTOTUNE = tf.data.AUTOTUNE

    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.12),
        layers.RandomContrast(0.15),
    ], name="data_augmentation")

    # Aumentación SOLO en el dataset, NO dentro del modelo.
    # Así evitamos errores al guardar el modelo en Windows/Keras.
    train_ds = train_ds.shuffle(1000, seed=SEED)
    train_ds = train_ds.map(
        lambda x, y: (data_augmentation(x, training=True), y),
        num_parallel_calls=AUTOTUNE
    )
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    # MobileNetV2 espera valores en rango [-1, 1]
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="preprocess")(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="pooling")(x)
    x = layers.Dropout(0.35, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name="agro_quality_ai")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0008),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.4,
            patience=3,
            min_lr=0.00001
        )
    ]

    print("\nEntrenando cabeza del modelo...")
    history_1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights
    )

    print("\nFine-tuning ligero...")
    base_model.trainable = True

    # Congelamos casi todo y solo ajustamos las últimas capas.
    for layer in base_model.layers[:-25]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history_2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max(5, args.epochs // 3),
        callbacks=callbacks,
        class_weight=class_weights
    )

    final_keras = output_dir / "agro_model.keras"
    final_h5 = output_dir / "agro_model.h5"

    model.save(final_keras)
    print(f"\nModelo guardado en formato Keras: {final_keras}")

    # También guardamos H5 para convertirlo fácilmente a TensorFlow.js.
    try:
        model.save(final_h5)
        print(f"Modelo guardado en formato H5: {final_h5}")
    except Exception as e:
        print("\nNo se pudo guardar H5, pero el .keras sí quedó creado.")
        print("Error H5:", e)

    metadata = {
        "modelName": "Agro Quality AI",
        "inputSize": IMG_SIZE,
        "labels": class_names,
        "classes": class_names,
        "decisionRules": {
            "goodSuffix": "_buena",
            "badSuffix": "_mala",
            "unknownClass": "no_reconocido",
            "minConfidenceRecommended": 0.72
        }
    }

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    with open(output_dir / "labels.txt", "w", encoding="utf-8") as f:
        for c in class_names:
            f.write(c + "\n")

    # Guardar historial de entrenamiento en JSON sencillo
    hist = {
        "stage_1": {k: [float(x) for x in v] for k, v in history_1.history.items()},
        "stage_2": {k: [float(x) for x in v] for k, v in history_2.history.items()}
    }
    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)

    print("\nListo.")
    print("Archivos esperados:")
    print(f"  {output_dir / 'agro_model.keras'}")
    print(f"  {output_dir / 'agro_model.h5'}")
    print(f"  {output_dir / 'metadata.json'}")
    print(f"  {output_dir / 'labels.txt'}")
    print("\nAhora ejecuta:")
    print("  python 03_convertir_tfjs.py")

if __name__ == "__main__":
    main()
