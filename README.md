# Entrenamiento IA - Agro Quality AI

Este paquete prepara el entrenamiento de un modelo propio para reconocer:

- palta_buena
- palta_mala
- mango_bueno
- mango_malo
- jengibre_bueno
- jengibre_malo
- curcuma_buena
- curcuma_mala
- no_reconocido

La salida final será compatible con la app React:

public/models/agro/model.json
public/models/agro/metadata.json
public/models/agro/*.bin

## Opción rápida recomendada para la demo

1. Instala Python 3.10 o 3.11.
2. Abre terminal en esta carpeta.
3. Ejecuta:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python 01_descargar_imagenes.py --por-consulta 35
```

4. Revisa manualmente la carpeta `dataset_raw`.
   Borra imágenes incorrectas, repetidas, caricaturas, fondos raros o muy borrosas.

5. Entrena:

```bash
python 02_entrenar_modelo.py --epochs 25
```

6. Convierte a TensorFlow.js:

```bash
python 03_convertir_tfjs.py
```

7. Copia la carpeta generada:

```text
public/models/agro/
```

dentro de tu proyecto React.

8. En tu `.env.local`, asegúrate de tener:

```env
VITE_AGRO_MODEL_URL=/models/agro/model.json
VITE_AGRO_METADATA_URL=/models/agro/metadata.json
VITE_MIN_MODEL_CONFIDENCE=0.72
VITE_API_URL=http://localhost:4000
```

## Importante

La clase `no_reconocido` es obligatoria. Ahí debes poner mandarina, naranja, manzana,
plátano, botella, mano, mesa, fondo vacío, tomate, limón, etc.

Si no entrenas `no_reconocido`, el modelo intentará clasificar cualquier cosa como palta,
mango, jengibre o cúrcuma.
