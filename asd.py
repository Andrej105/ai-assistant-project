from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

docs_path = BASE_DIR / "data" / "docs"

print("Путь к папке:", docs_path)

for path in docs_path.glob("*"):
    print(path)