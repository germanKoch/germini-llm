from tokenizers import Tokenizer
from germini_llm.config import TOKENIZER_PATH

# Загрузка из локального файла
tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

# Или напрямую с Hugging Face (если установлен huggingface_hub)
# tokenizer = Tokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

# Кодирование текста
text = "Привет, мир! Как дела?"
encoded = tokenizer.encode(text)

print("ID токенов:", encoded.ids)
print("Сами токены:", encoded.tokens)

# Декодирование обратно в текст
decoded = tokenizer.decode(encoded.ids)
print("Декодированный текст:", decoded)
