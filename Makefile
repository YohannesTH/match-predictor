.PHONY: install test lint check backtest predict app

install:
	python -m pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

check: lint test

backtest:
	python scripts/run_backtest.py

predict:
	python predict.py Arsenal Chelsea

app:
	streamlit run app.py
