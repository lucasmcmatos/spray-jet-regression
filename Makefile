# Comandos do projeto (todos rodam pelo uv). Use: make <alvo>

.PHONY: database test mlr pcr pls compare nested predict-example

database:      ## Lê os CSVs brutos e gera data/processed/database.csv
	uv run python -m src.data.create_database

test:          ## Roda os testes
	uv run pytest

mlr:           ## Busca de entradas e grau da MLR (Modelos A e B)
	uv run python -m src.model.train_mlr

pcr:           ## Busca da PCR (Modelos A e B; ~3 min)
	uv run python -m src.model.train_pcr

pls:           ## Busca da PLS (Modelos A e B; ~11 min)
	uv run python -m src.model.train_pls

compare:       ## Tabela comparativa e teste de extrapolação
	uv run python -m src.model.compare

nested:        ## Validação aninhada (~4 min)
	uv run python -m src.model.nested

predict-example: ## Prediz em lote o exemplo de data/examples
	uv run python -m src.model.predict --input data/examples/input_example.csv
