from pathlib import Path

dataset = Path("dataset_raw")

if not dataset.exists():
    print("No existe dataset_raw")
    raise SystemExit

print("Conteo por clase después de limpieza:\n")

for carpeta in sorted(dataset.iterdir()):
    if carpeta.is_dir():
        total = 0
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif"):
            total += len(list(carpeta.rglob(ext)))
        print(f"{carpeta.name}: {total}")
