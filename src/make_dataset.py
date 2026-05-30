import os, logging
import shutil
from pathlib import Path
from dotenv import load_dotenv
from torchgeo.datasets import RESISC45

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / '.env')
from kaggle.api.kaggle_api_extended import KaggleApi
from tqdm import tqdm


logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

OUTPUT_DIR = Path("./data/raw/")

RESISC45_TEMP_FILES = ['NWPU-RESISC45.zip', 'resisc45-test.txt', 'resisc45-train.txt', 'resisc45-val.txt']

# Nombres originales de los datasets
DATASETS = {
    "AID": "jiayuanchengala/aid-scene-classification-datasets",
    "Cityscape Dataset": "yessicatuteja/skycity-the-city-landscape-dataset",
    "Aerial_Landscapes": "ankit1743/skyview-an-aerial-landscape-dataset"
    }


def download_resisc45(output_path: Path) -> None:
    target_dir = output_path / "NWPU-RESISC45"

    if target_dir.exists():
        logging.info(f"El directorio {target_dir} ya existe.")
        return
    try:
        logging.info("Iniciando descarga del dataset RESISC45")
        RESISC45(root=str(output_path), download=True, checksum=True)
        
        #Limpieza de archivos
        for file_name in RESISC45_TEMP_FILES:
            file_path = output_path / file_name
            if file_path.exists():
                file_path.unlink()
    except Exception as e:
        logging.error(f"error durante la descarga o limpieza: {e}")


def download_dataset(api, name, dataset, download_path) -> None:
    os.makedirs(download_path, exist_ok=True)

    if (Path(OUTPUT_DIR) / name).exists():
        print(f"El directorio de <{name}> no está vacío. Saltando descarga del dataset...")
        return
    
    print(f"Descargando y descomprimiendo en {download_path}...")
    api.dataset_download_files(dataset, path=download_path, unzip=True)
    print("¡Proceso completado!")


def clean_categories(output_path: Path) -> None:
    rename_rules = {
        "NWPU-RESISC45": {
            "baseball_diamond": "BaseballField",
            "circular_farmland": "farmland",
            "commercial_area": "commercial",
            "dense_residential": "residential",
            "farmland": "agriculture",
            "industrial_area": "industrial",
            "meadow": "grassland",
            "medium_residential": "residential",
            "parking_lot": "parking",
            "rectangular_farmland": "farmland",
            "sparse_residential": "residential",
            "storage_tank": "StorageTanks",
        },
        "AID": {
            "Center": "dome_structure",
            "DenseResidential": "residential",
            "Farmland": "agriculture",
            "Meadow": "grassland",
            "MediumResidential": "residential",
            "Pond": "lake",
            "Port": "harbor",
            "SparseResidential": "residential",
            "Viaduct": "highway",
        },
        "Aerial_Landscapes": {
            "Port": "harbor",
        }
    }
    for dataset, mapping in rename_rules.items():
        dataset_path = output_path / dataset

        for old_name, new_name in mapping.items():
            old_path = dataset_path / old_name
            new_path = dataset_path / new_name

            if not old_path.exists():
                print(f"{old_path} no existe, se omite.")
                continue

            # If target folder already exists, merge contents
            if new_path.exists():
                for item in old_path.iterdir():
                    target = new_path / item.name
                    if target.exists():
                        print(f"{target} ya existe, se omite.")
                    else:
                        shutil.move(str(item), str(target))
                old_path.rmdir()
                print(f"Contenido de {old_name} movido a {new_name}")

            else:
                old_path.rename(new_path)
                print(f"{old_name} -> {new_name}")


def main():
    api = KaggleApi()
    api.authenticate()
    download_resisc45(OUTPUT_DIR)

    for name, dataset in tqdm(DATASETS.items(), desc="Datasets", unit="dataset"):
        download_dataset(api, name, dataset, OUTPUT_DIR)
    clean_categories(OUTPUT_DIR)

if __name__ == "__main__":
    main()