# Forward-Forward проти backpropagation (MNIST)

- `ff_vs_backprop.ipynb` — ноутбук з експериментами та висновками.
- `ffexp.py` — реалізація FF, BP та допоміжні функції.
- `results_full_cache.zip` — кеш результатів повного прогону (навчені моделі, криві точності).

## Запуск

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
unzip results_full_cache.zip  # створює results_full/; без нього повний прогін триває кілька годин
```

Далі відкрити `ff_vs_backprop.ipynb` і виконати Run All. MNIST завантажиться автоматично в `data/`.
Для швидкої перевірки без кешу можна поставити `QUICK = True` у першій клітинці коду.
