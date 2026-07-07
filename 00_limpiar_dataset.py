from pathlib import Path
from PIL import Image, UnidentifiedImageError
import shutil
import argparse

EXT_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

def safe_name(path: Path) -> str:
    return "__".join(path.parts)

def limpiar_dataset(dataset_dir: Path, invalid_dir: Path, convertir_webp: bool = True):
    invalid_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    convertidas = 0
    movidas = 0
    ok = 0

    for path in list(dataset_dir.rglob("*")):
        if not path.is_file():
            continue

        total += 1
        ext = path.suffix.lower()

        if ext not in EXT_VALIDAS:
            destino = invalid_dir / safe_name(path.relative_to(dataset_dir))
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destino))
            movidas += 1
            print(f"[NO IMAGEN] Movido: {path}")
            continue

        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                img = img.convert("RGB")

                if convertir_webp and ext == ".webp":
                    nuevo = path.with_suffix(".jpg")
                    img.save(nuevo, "JPEG", quality=92)
                    path.unlink()
                    convertidas += 1
                    print(f"[WEBP -> JPG] {nuevo}")

                elif ext in {".jpg", ".jpeg"}:
                    img.save(path, "JPEG", quality=92)
                    ok += 1

                else:
                    ok += 1

        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as e:
            destino = invalid_dir / safe_name(path.relative_to(dataset_dir))
            destino.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.move(str(path), str(destino))
            except Exception:
                pass
            movidas += 1
            print(f"[CORRUPTA] Movido: {path} | Error: {e}")

    print("\n=== RESUMEN LIMPIEZA ===")
    print(f"Archivos revisados: {total}")
    print(f"Imágenes OK: {ok}")
    print(f"WEBP convertidas a JPG: {convertidas}")
    print(f"Archivos movidos a inválidos: {movidas}")
    print(f"Carpeta inválidos: {invalid_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset_raw")
    parser.add_argument("--invalidos", default="dataset_invalidos")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    invalid_dir = Path(args.invalidos)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta: {dataset_dir}")

    limpiar_dataset(dataset_dir, invalid_dir)

if __name__ == "__main__":
    main()
