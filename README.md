# Representment Optimization

ML-пайплайн для оптимізації рішень щодо оскарження карткових спорів (чарджбеків).

## Бізнес-метрика

- **Ціль (`won`):** `1` — спір виграно, `0` — програно.
- **Виграш:** $V_i = 0.2 \times \text{amount}_i$ (`amount_usd`), **вартість дії:** $C = 6\text{ USD}$.
- **Score:** $\sum_{i:\,\text{decision}_i = 1} (V_i \cdot \text{won}_i - 6)$ (бейзлайн — «боротися завжди»).
- **Поріг доцільності:** $p_i \times V_i > 6$ (при `amount_usd` $\le 30$ боротьба завжди збиткова).

## Структура проєкту

```text
├── src/
│   ├── config.py           # Константи та межі temporal split
│   ├── data_cleaning.py    # Очищення даних і відновлення сум
│   ├── features.py         # Генерація ознак без data leakage
│   ├── metrics.py          # ML-метрики та бізнес-Score
│   ├── models.py           # Навчання та калібрування моделей
│   ├── decision_policy.py  # Оптимізація порогу прийняття рішень
│   └── pipeline.py         # End-to-end запуск пайплайну
├── notebooks/
│   ├── 01_eda_and_data_quality.ipynb
│   ├── 02_modeling_and_calibration.ipynb
│   └── 03_final_business_report.ipynb
├── artifacts/figures/      # Графіки для звіту та презентації
├── tests/                  # Перевірка інваріантів пайплайну
└── requirements.txt

```

## Швидкий старт

1. Встановити залежності:
```bash
pip install -r requirements.txt

```


2. Покласти `dataset.csv` у корінь проєкту (файл ігнорується Git).
3. Запустити пайплайн або відкрити Jupyter-файли в `notebooks/`:
```bash
python -m src.pipeline

```
