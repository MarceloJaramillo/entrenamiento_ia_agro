import shutil
import subprocess
from pathlib import Path

def ejecutar(cmd):
    print("\nEjecutando:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

def main():
    modelo_dir = Path("modelo_entrenado")
    h5_path = modelo_dir / "agro_model.h5"
    keras_path = modelo_dir / "agro_model.keras"
    metadata_path = modelo_dir / "metadata.json"

    salida = Path("public") / "models" / "agro"

    if salida.exists():
        shutil.rmtree(salida)
    salida.mkdir(parents=True, exist_ok=True)

    if h5_path.exists():
        entrada = h5_path
    elif keras_path.exists():
        entrada = keras_path
    else:
        raise FileNotFoundError(
            "No existe modelo_entrenado/agro_model.h5 ni modelo_entrenado/agro_model.keras. "
            "Primero ejecuta 02_entrenar_modelo.py"
        )

    cmd = [
        "tensorflowjs_converter",
        "--input_format=keras",
        str(entrada),
        str(salida)
    ]

    ejecutar(cmd)

    if metadata_path.exists():
        shutil.copy(metadata_path, salida / "metadata.json")
    else:
        print("ADVERTENCIA: no se encontró metadata.json")

    print("\nConversión terminada.")
    print("Copia esta carpeta a tu proyecto React:")
    print(salida.resolve())
    print("\nDebe quedar así en tu app:")
    print("public/models/agro/model.json")
    print("public/models/agro/metadata.json")
    print("public/models/agro/group1-shard...")

if __name__ == "__main__":
    main()
