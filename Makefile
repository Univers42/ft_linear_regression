# ft_linear_regression — task runner (the project itself is pure Python).
PY := python3

.PHONY: all train predict precision plot test bench lint format clean fclean re

all: train

train:
	$(PY) train.py

bench:
	$(PY) bench.py

predict:
	$(PY) predict.py

precision:
	$(PY) precision.py

plot:
	$(PY) plot.py

test:
	$(PY) -m unittest discover -s tests -v

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

clean:
	rm -rf __pycache__ tests/__pycache__ .ruff_cache

fclean: clean
	rm -f theta.csv regression.svg regression.png

re: fclean all
