FROM ghcr.io/astral-sh/uv:0.13.0-python3.12-trixie-slim
WORKDIR /app
COPY ML/m4_service/requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt
COPY utils/delete_salary.py utils/salary_normalization.py utils/
COPY ML/text_features/conditions.py ML/text_features/redaction.py ML/text_features/
COPY ML/normalized_salary/data.py ML/normalized_salary/
COPY ML/text_features/workload.py ML/text_features/salary_leakage.py ML/text_features/
COPY ML/m4_service/schedule.py ML/m4_service/format_meta.py ML/m4_service/
ADD ML/models/2026-12-10_blend_rules/runtime.tar.gz ML/m4_service/bundle/
RUN uv pip install --system --no-cache lxml==6.1.3
COPY utils/title_flags.py utils/vacancy_labels.py utils/build_experiment_datasets.py utils/professions.py utils/
COPY utils/data/russian_cities.csv utils/data/russian_cities_extra.csv utils/data/
COPY ML/m4_service/app.py ML/m4_service/index.html ML/m4_service/inputs.py ML/m4_service/avito.py ML/m4_service/card_fields.py ML/m4_service/
RUN uv pip install --system --no-cache scikit-learn==1.7.2
COPY finally/market_classifier.py finally/market_rules.py finally/market_reference.py finally/predict_market_status.py finally/
COPY finally/models/*.cbm finally/models/
COPY finally/rules_source/kostya_rules.py finally/rules_source/
COPY ML/m4_service/offer.py ML/m4_service/offers.json.gz ML/m4_service/market_v5.py ML/m4_service/dom.js ML/m4_service/
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-u", "-m", "ML.m4_service.app"]
