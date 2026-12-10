from pathlib import Path

# .resolve() превращает путь в абсолютный и убирает симлинки
# .parents[0] — папка src/, .parents[1] — корень проекта
PROJECT_DIR = Path(__file__).resolve().parents[2]
RESOURCE_DIR = PROJECT_DIR / "resource"
print(RESOURCE_DIR)