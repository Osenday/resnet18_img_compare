import os
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
from tqdm import tqdm

# Pending path configuration (parents)
OUTPUT_DIR = "./data/raw/"

DATASETS = {
    "AID": "jiayuanchengala/aid-scene-classification-datasets",
    "Cityscape Dataset": "yessicatuteja/skycity-the-city-landscape-dataset",
    "Aerial_Landscapes": "ankit1743/skyview-an-aerial-landscape-dataset"}


def download_dataset(api, name, dataset, download_path):
    os.makedirs(download_path, exist_ok=True)

    if (Path(OUTPUT_DIR) / name).exists():
        print(f"El directorio de <{name}> no está vacío. Saltando descarga del dataset...")
        return
    
    print(f"Descargando y descomprimiendo en {download_path}...")
    api.dataset_download_files(dataset, path=download_path, unzip=True)

    print("¡Proceso completado!")


def main():
    # API authentication
    api = KaggleApi()
    api.authenticate()    
    for name, dataset in tqdm(DATASETS.items(), desc="Datasets", unit="dataset"):
        download_dataset(api, name, dataset, OUTPUT_DIR)


if __name__ == "__main__":
    main()