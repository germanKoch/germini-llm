from pathlib import Path

# .resolve() превращает путь в абсолютный и убирает симлинки
# .parents[2] — корень проекта над src/germini_llm/
PROJECT_DIR = Path(__file__).resolve().parents[2]
RESOURCE_DIR = PROJECT_DIR / "resource"
TOKENIZER_PATH = RESOURCE_DIR / "tokenizer" / "germini_bpe_tokenizer.json"
