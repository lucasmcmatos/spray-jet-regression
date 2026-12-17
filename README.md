# spray-jet-regression

Modelos de regressão (MLR, PCR e PLS) que **preveem o diâmetro e a velocidade de um jato de spray** a partir de simulações CFD. O objetivo é acelerar o estudo do jato: dado o diâmetro do orifício e a posição de interesse, o modelo devolve o que a simulação calcularia, sem rodá-la.

## Em resumo (para quem não é da área)

- **O problema.** Engenheiros estudam jatos de spray (como os de injetores) com simulações de computador. Cada simulação é cara e demorada, e responde a uma única configuração.
- **O que eu construí.** Uma ferramenta que recebe o tamanho do orifício e a posição de interesse e devolve, em segundos, **a largura do jato e a velocidade naquele ponto**, sem rodar uma simulação nova. Funciona para um ponto ou para uma planilha inteira.
- **Quão bem funciona.**
  - **Largura do jato:** erro típico de cerca de 0,4 mm em larguras de 8 a 41 mm, ou seja, em torno de 2%.
  - **Velocidade:** na maior parte da região analisada, o erro típico fica perto de 10%. Perto do centro do jato, onde a velocidade muda de forma muito brusca, o erro sobe para 20% a 50%. Isso está medido, documentado e é sinalizado pela própria ferramenta.
  - A ferramenta só responde dentro da faixa que foi estudada e **recusa** pedidos fora dela, em vez de dar um número sem garantia.
- **O que o projeto demonstra.** Tirar um resultado útil de **pouquíssimos dados** (36 simulações), validar de um jeito que não engana, dizer com clareza onde o modelo funciona e onde não funciona, e entregar algo que outra pessoa consegue usar.

## Como abordei o problema

O ponto de partida era desfavorável: **poucos dados** (36 simulações e uma única variável de projeto), um alvo que não vinha pronto (não existia uma coluna "diâmetro do jato") e uma malha de medição mais grossa que o próprio jato. Com tão pouca informação, o risco principal não é escolher o modelo errado, e sim tirar conclusões falsas. A estratégia foi:

1. **Diagnosticar antes de modelar.** Uma análise exploratória com perguntas definidas mostrou como a velocidade se comporta, onde os dados são confiáveis e onde não são (por exemplo, o efeito da borda do domínio simulado, que foi cortado).
2. **Construir o que faltava, de forma reproduzível.** O diâmetro do jato foi definido a partir do perfil de velocidade, por uma regra explícita (onde a velocidade cai a 5% do valor no eixo). Isso substituiu uma marcação manual que era ruidosa e limitada pela grade.
3. **Dividir o problema em duas etapas encadeadas.** Seguindo a orientação de usar um modelo por saída, propus dois modelos que trabalham em sequência:
   - **Modelo A** (diâmetro e posição ao longo do jato → largura do jato): responde *até onde o jato vai* naquela posição.
   - **Modelo B** (diâmetro, posição e distância ao eixo → velocidade): responde *com que velocidade o fluido passa* num ponto.
   - Na prática, o Modelo A diz onde está a borda do jato, e o Modelo B dá a velocidade nos pontos escolhidos dentro dele.

   Essa divisão vale a pena com poucos dados por três motivos. Cada saída tem a sua unidade natural (uma largura por corte, 360 exemplos, e uma velocidade por ponto, 11.880 exemplos), então nenhuma informação é repetida artificialmente. Cada modelo fica mais simples e é validado separadamente. E o resultado de cada etapa é interpretável.
4. **Usar o conhecimento físico a favor do modelo.** A velocidade foi modelada em escala logarítmica, porque varia de milésimos a centenas de m/s. A distância foi medida também em "diâmetros do orifício", porque o núcleo do jato dura cerca de 10 diâmetros para qualquer tamanho de orifício.
5. **Validar como no uso real.** Os modelos sempre foram testados em simulações inteiras que nunca tinham visto. Uma validação aninhada mediu o quanto a escolha dos ajustes inflava os números. Testes de extrapolação definiram a faixa em que o modelo é confiável.
6. **Comparar os métodos em condições iguais.** MLR, PCR e PLS passaram pela mesma busca e pela mesma validação. Quando havia empate, prevalecia a configuração mais simples.
7. **Entregar de forma utilizável e segura.** Um script de predição para um ponto ou um lote, que recusa entradas fora da faixa validada e avisa quando a resposta é menos confiável.

## Resumo dos resultados

Validação aninhada e agrupada por simulação (a escolha do grau e do número de componentes é refeita dentro de cada fold de treino):

| Saída | Modelo | RMSE | MAE | R² |
|---|---|---|---|---|
| Diâmetro (mm) | MLR | 0,381 | 0,263 | 0,9980 |
| Diâmetro (mm) | PCR | 0,381 | 0,263 | 0,9980 |
| Diâmetro (mm) | PLS | 0,375 | 0,259 | 0,9981 |
| Velocidade (log10 m/s) | MLR | 0,163 | 0,084 | 0,924 |
| Velocidade (log10 m/s) | PCR | **0,145** | 0,082 | 0,940 |
| Velocidade (log10 m/s) | PLS | 0,151 | 0,083 | 0,935 |

Na escala original, a velocidade tem RMSE de 20,3 m/s (R² 0,83) na MLR e de 14,5 m/s (R² 0,91) na PCR e 14,7 m/s (R² 0,91) na PLS. Para a velocidade, PCR e PLS superam a MLR de forma consistente. Para o diâmetro, os três empatam.

## Dados

- 36 simulações, uma para cada diâmetro inicial D de 2,8 a 9,8 mm (passo de 0,2 mm).
- Cada simulação tem 10 cortes transversais ao longo do jato (X de 0,5 a 90,5 mm) e, em cada corte, 48 a 50 pontos ao longo do raio (Y, de 0 a cerca de 0,3 m), com pressão e velocidade.
- Os CSVs brutos (`data/raw/`) e a base processada (`data/processed/`) não são versionados. O parser (`src/data/create_database.py`) lê os blocos de cada arquivo, converte unidades (a pressão aparece em atm ou em Pa) e descarta pontos sem valor, gerando `data/processed/database.csv` com 17.520 linhas.

## Formulação

Dois modelos separados, porque as saídas têm unidades de observação diferentes.

- **Modelo A, diâmetro** (uma linha por corte, 360 linhas). Entradas: D e X. O diâmetro é definido como 2 × o raio onde a velocidade cai a 5% da velocidade no eixo, com interpolação em log entre dois pontos da grade.
- **Modelo B, velocidade** (uma linha por ponto, 11.880 linhas). Entradas: D, X e Y. O alvo é `log10(Velocity)`, porque a velocidade cobre várias ordens de grandeza. Pontos com Y > 0,20 m são descartados, por sofrerem efeito do limite do domínio.

Pressão e velocidade locais **não** são entradas: são saídas da simulação, e usá-las seria vazamento de informação. A velocidade só é usada para construir o rótulo do diâmetro.

Uso combinado: escolhe-se D e X, o Modelo A dá o diâmetro e portanto o raio, escolhe-se Y entre 0 e o raio, e o Modelo B dá a velocidade nesse ponto.

## Método

- **Pipeline:** padronização das entradas, expansão polinomial (potências e interações), e então MLR, PCR (PCA via SVD seguida de regressão) ou PLS. A padronização antes do polinômio evita colinearidade artificial entre os termos.
- **Busca:** para cada modelo testam-se todos os subconjuntos de entradas, graus de 1 a 10 (com no máximo 500 termos) e, em PCR e PLS, o número de componentes. Entre os candidatos até 1% acima do melhor RMSE, fica o mais simples.
- **Validação:** agrupada por simulação (`GroupKFold`, 6 folds). Pontos da mesma simulação são muito parecidos, e o uso real é prever um D que o modelo não viu. A validação aninhada reestima o grau e os componentes dentro de cada fold de treino, para medir o otimismo de escolher entre muitos candidatos (2,7 a 4,6% no diâmetro e 27 a 34% na velocidade).

## Prever com os modelos

`src/model/predict.py` ajusta os modelos escolhidos (MLR, PCR ou PLS) com as 36 simulações e prevê para novos pontos. As entradas são em **milímetros**: `D` (diâmetro do orifício), `X` (distância ao orifício) e, opcionalmente, `Y` (distância ao eixo). As saídas são o diâmetro e o raio do jato em mm e a velocidade em m/s.

```bash
# um ponto (sem --model: PLS para o diâmetro e PCR para a velocidade)
uv run python -m src.model.predict --D 5.0 --X 40 --Y 10

# escolhendo o modelo (o mesmo nos dois) ou cada um separadamente
uv run python -m src.model.predict --D 5.0 --X 40 --Y 10 --model MLR
uv run python -m src.model.predict --D 5.0 --X 40 --Y 10 --diameter-model PCR --velocity-model PLS

# só o diâmetro (sem Y)
uv run python -m src.model.predict --D 6 --X 50.5

# lote: CSV com as colunas D_mm, X_mm e (opcional) Y_mm
uv run python -m src.model.predict --input data/examples/input_example.csv --output predicoes.csv
```

Colunas de saída: `diameter_mm`, `radius_mm`, `velocity_ms`, `inside_jet` (o ponto está dentro da largura prevista do jato), `velocity_reliability` e `status`. Pontos fora da faixa de validade (D de 2,8 a 9,8 mm, X de 0,5 a 90,5 mm, Y até 196 mm) **não são previstos**, e o motivo aparece em `status`. Em Python: `SprayJetPredictor(diameter_model="PLS", velocity_model="PCR").predict(dataframe)`.

## Limitações

- **Faixa de validade:** D de 2,8 a 9,8 mm, X de 0,5 a 90,5 mm e Y até 0,20 m. Os polinômios de grau alto não extrapolam: ao deixar de fora parte da faixa de D, o erro explode.
- **O "diâmetro" é uma largura do perfil de velocidade**, e não uma medida física do jato. A grade de Y tem passo fixo de cerca de 6,1 mm, maior que o raio do jato (1,4 a 4,9 mm), então só o ponto do eixo cai dentro dele. O resultado depende da fração do limiar (5%).
- **O erro da velocidade depende da região.** As métricas agregadas são dominadas pela cauda lenta (Y ≥ 25 mm, 85% dos pontos), onde o erro relativo mediano é de 8 a 10%. Perto do eixo (Y < 25 mm), onde está o jato, o erro mediano é de 22% a 48%, porque o perfil cai de forma quase abrupta de 320 m/s para alguns m/s entre dois pontos da grade e o polinômio não reproduz essa quebra. A coluna `velocity_reliability` sinaliza isso.
- A escolha das entradas não está dentro da validação aninhada, então resta um pouco de otimismo.

## Como usei IA neste projeto

Usei IA em duas frentes complementares, as duas dentro de um processo que eu defini: **pesquisa** (entender o problema e a literatura) e **engenharia** (implementar, testar e validar). A IA acelerou as duas. **As decisões sobre os dados, a modelagem e o que seria afirmado continuaram comigo.**

### Duas frentes: pesquisa e engenharia

- **Pesquisa científica.** Usei um aplicativo de IA de desktop, com um projeto dedicado a este trabalho. Ali, combinei skills de pesquisa (*deep research* e *academic paper*) com conectores para bases científicas, como o arXiv. Com isso, levantei e li a literatura mais recente sobre o tema, comparei abordagens e trouxe para o projeto o embasamento de cada escolha de método. A pesquisa seguiu um roteiro: pergunta, busca nas bases, leitura e verificação das fontes, e síntese. Não foi uma conversa solta.
- **Engenharia.** No editor, usei um assistente de código com IA como par de programação e de análise para construir o pipeline: parser, análise exploratória, modelos, validação e predição. Essa frente é a que está descrita em detalhe abaixo.

As duas frentes se alimentaram uma da outra. A literatura orientou o que testar, e os resultados do código mostraram o que a literatura não cobria para este conjunto de dados.

### O desafio

Não era um problema de "muitos dados e um modelo potente". Era o contrário:

- **Base pequena:** 36 simulações, com uma única variável de projeto (o diâmetro do orifício).
- **Alvo que não existia pronto:** o diâmetro do jato não vinha nos dados. Ele precisou ser definido a partir dos perfis de velocidade.
- **Grade grosseira:** o passo radial da malha exportada (6,1 mm) é maior que o raio do próprio jato (1,4 a 4,9 mm).
- **Prazo curto.**

Nesse cenário, o maior risco não é escolher o modelo errado. É **se enganar com métricas bonitas**. O processo foi desenhado para evitar isso.

### Como estruturei o trabalho

1. **Contexto persistente e explícito.** Mantive um arquivo de contexto do projeto com o objetivo, os dados, as regras de trabalho, as decisões tomadas (cada uma com motivo e evidência) e o que estava em aberto. O assistente o lia antes de agir, e ele era atualizado a cada etapa. No fim, virou o diário de decisões e a base do material do artigo.
2. **Entender antes de agir.** Antes de qualquer código, o assistente precisava descrever com as próprias palavras o que entendeu e listar o que não sabia. Eu corrigia antes de começar.
3. **Etapas pequenas com checkpoint.** O trabalho seguiu a ordem base de dados, análise exploratória, modelos e validação final, em blocos curtos. Em cada bloco, o código vinha com a explicação do que faz e por quê, e eu rodava e confirmava antes do próximo.
4. **Itens em aberto são perguntas, não decisões.** O assistente propunha opções com evidência, e eu decidia. Alguns exemplos de decisões minhas: o limiar de 5% que define o diâmetro, o corte radial em 0,20 m, o teto de grau 10 e 500 termos na busca, a ordem MLR, PCR e PLS pedida pelo orientador, dispensar modelos extras e trocar as entradas do PLS depois da validação aninhada.
5. **Aprendizado ativo.** Nas decisões sobre os dados e nos pontos centrais do método, eu explicava trechos do código antes de seguir, e o assistente corrigia o meu raciocínio quando necessário. Por exemplo: por que a ortogonalidade dos componentes permite avaliar todos os tamanhos de PCR com um único ajuste.
6. **Crítica obrigatória.** A instrução era contra-argumentar antes de concordar e marcar como incerto o que não tivesse sido verificado rodando código.

### Segurança e controle

- **O versionamento ficou comigo.** O assistente não faz commit, push nem altera o histórico. Cada mudança passou pela minha revisão do diff antes do meu commit.
- **Fatos verificados, não presumidos.** Comportamentos de biblioteca, contagens e números de resultado foram conferidos executando código, e não assumidos.
- **Testes como rede de proteção.** São 25 testes, incluindo um que prova que a avaliação acelerada do PCR e do PLS dá exatamente o mesmo resultado que ajustar cada modelo direto.
- **Sem vazamento de informação.** Pressão e velocidade locais nunca entram como entrada, porque são saídas da simulação.
- **Escopo vigiado.** Numa checagem, o assistente rodou um modelo fora da ordem combinada. Ele mesmo relatou o desvio, o resultado foi descartado e uma regra explícita foi adicionada ao contexto para impedir a repetição.

### Rigor que o processo trouxe

Cada linha abaixo foi um problema levantado durante o trabalho, verificado com dados e transformado em decisão:

| Achado | Evidência | Consequência |
|---|---|---|
| A grade é mais grossa que o jato | passo de 6,1 mm contra raio de 1,4 a 4,9 mm | o "diâmetro" foi definido e declarado como largura do perfil de velocidade |
| O VIF alto era artefato de escala | VIF de até 18 caiu para 1,0 ao centralizar | centralização no pipeline; a justificativa de PCR e PLS foi revista |
| Redundância exata entre entradas | D · (X/D) = X; posto 15 de 19 termos | a busca de entradas elimina a redundância |
| Melhor grau na borda da grade | o erro continuava caindo no grau 4 | a busca foi estendida; o teste de extrapolação mostrou o erro explodindo (89 mm) |
| Métricas otimistas pela seleção | a validação aninhada subiu o RMSE da velocidade de 27% a 34% | os números reportados são os aninhados |
| Falha localizada num fold | PLS com +151% de erro num caso de canto (d2_8) | troca das entradas do PLS, depois aninhado refeito |
| Métrica agregada escondendo erro | 22% a 48% de erro mediano perto do eixo, contra 8% a 10% na cauda | análise por região e aviso de confiabilidade no script de predição |
| Faixa de validade | extrapolar em D quebra os polinômios | o script recusa pontos fora da faixa de treino |

### Desempenho

- A busca do PCR caiu de **8,5 minutos para 15 segundos**, avaliando todos os números de componentes com um único ajuste por fold. Um teste garante que o resultado não mudou.
- Com isso, deu para testar dezenas de milhares de configurações (mais de 20 mil só no PCR da velocidade) e ainda rodar a validação aninhada, sem sacrificar o rigor por causa do prazo.

### O que eu levo disso

A IA acelera muito a implementação, os testes e a exploração de alternativas. O valor do projeto, porém, está no julgamento: o que medir, como validar com poucos dados, quando desconfiar de um número bom e o que declarar como limitação. Usei a IA para ampliar esse julgamento, e não para substituí-lo.

## Como rodar

Requer Python 3.13 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # instala as dependências
uv run python -m src.data.create_database   # gera data/processed/database.csv (precisa dos CSVs em data/raw)
uv run pytest                            # testes
uv run python -m src.model.train_mlr     # busca da MLR (também train_pcr e train_pls)
uv run python -m src.model.compare       # tabela comparativa e teste de extrapolação
uv run python -m src.model.nested        # validação aninhada
```

O `Makefile` traz os mesmos comandos como alvos (`make database`, `make test`, `make compare`, `make nested` e `make predict-example`).

## Estrutura

```
src/data/create_database.py     parser dos CSVs brutos
src/data/build_model_tables.py  tabelas dos Modelos A e B
src/model/common.py             validação agrupada e busca
src/model/train_mlr.py          MLR
src/model/train_pcr.py          PCR
src/model/train_pls.py          PLS
src/model/compare.py            comparação e extrapolação
src/model/nested.py             validação aninhada
src/model/predict.py            predição de um ponto ou de um lote
data/examples/input_example.csv entrada de exemplo para o lote
notebooks/02-eda-spray-jet.ipynb  análise exploratória
tests/                          testes (espelham src/)
```

## Licença

Ver [LICENSE](LICENSE).
