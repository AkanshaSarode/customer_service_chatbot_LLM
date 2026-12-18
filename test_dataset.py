from pathlib import Path

from langchain_community.document_loaders.csv_loader import CSVLoader


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "dataset.csv"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    loader = CSVLoader(
        file_path=str(DATASET_PATH),
        source_column="prompt",
        encoding="cp1252",
    )
    documents = loader.load()

    print(f"Loaded {len(documents)} records from {DATASET_PATH}")
    for document in documents[:5]:
        print(document.page_content)
        print("-" * 40)


if __name__ == "__main__":
    main()
