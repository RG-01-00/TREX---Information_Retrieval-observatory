from backend.data_loader import DATASET_NAMES, load_dataset

for name in DATASET_NAMES:
    print(f"\nDownloading: {name}")
    docs, queries, qrels = load_dataset(name)
    print(f"Documents: {len(docs)} | Queries: {len(queries)}")
