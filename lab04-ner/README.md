# Лабораторная №4. NER для обезличивания медицинских текстов

Учебный эксперимент на полностью синтетическом русском корпусе. Сравниваются
регулярные выражения, SciBERT и RuBERT по строгому совпадению сущностей.
Используйте только данные генератора. Реальные записи и идентификаторы запрещены.

## Запуск

Из каталога `lab04-ner` в PowerShell с Python 3.13:

```powershell
python -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install transformers==4.57.3 numpy==2.5.5
& $py -m unittest discover -s tests -v
& $py corpus.py
& $py evaluate.py --rules-only
& $py download_models.py
& $py train.py scibert
& $py train.py rubert
& $py evaluate.py
```

`download_models.py` загружает только файлы публичных контрольных точек указанных
ревизий. Токенизация, обучение и оценка выполняются локально. Каталоги `runs/`
и `.venv/`, а также сгенерированный JSONL исключены из Git.

Быстрый сценарий для защиты состоит из тестов и `evaluate.py --rules-only`.
Команда `python mask_demo.py 8-0` выводит придуманный пример до и после
маскирования правилами. После обучения можно указать `--method scibert` или
`--method rubert`. Перекрытия объединяются, замены выполняются справа налево.

Постановка SciBERT основана на [исходном проекте](https://github.com/abrarmajeedi/BERT-based-medical-text-de-identification).
Из него взята архитектурная идея классификации токенов. Здесь своя BIO-схема,
собственный генератор и групповое разбиение.

- [Паспорт данных](data/README.md)
- [Отчёт](reports/lab04-report.md)
- [Паспорта модели и угроз](reports/model-and-threats.md)
