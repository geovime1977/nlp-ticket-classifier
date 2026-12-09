# NLP Ticket Classifier — Support Ticket Routing in Portuguese

Automatic classification of customer support tickets in Portuguese using TF-IDF + LinearSVC. Routes tickets to the correct team (billing, access, bug, question, cancellation) in milliseconds.

## Problem

A SaaS support operation receives hundreds of tickets daily as free-form Portuguese text. Manual triage to route each ticket to the right team wastes analyst time and slows down first-response time.

## Solution

TF-IDF vectorization + LinearSVC classifier trained on 330 augmented Portuguese support ticket templates across 5 categories.

## Results

| Metric | Value |
|---|---|
| Dataset | 330 tickets (200 templates × augmentation) |
| Best model | LinearSVC with TF-IDF 1-2grams |
| CV F1-macro | 0.8224 (±0.08), 5-fold |
| Test Accuracy | 90.9% |
| Test F1-macro | 89.8% |

### Per-category performance

| Category | Precision | Recall | F1 |
|---|---|---|---|
| cancelamento | 1.000 | 1.000 | 1.000 |
| faturamento | 1.000 | 0.923 | 0.960 |
| duvida | 0.900 | 0.900 | 0.900 |
| acesso | 0.933 | 0.875 | 0.903 |
| bug | 0.667 | 0.800 | 0.727 |

### Demo classifications

| Ticket | Predicted | Confidence |
|---|---|---|
| não estou conseguindo acessar minha conta | acesso | 85.1% |
| fui cobrado duas vezes no mês passado | faturamento | 81.8% |
| o botão de exportar PDF não aparece | bug | 80.8% |
| como configuro o webhook para notificações | duvida | 44.1% |
| quero encerrar meu contrato no final do mês | cancelamento | 62.4% |

Tickets with confidence < 50% are flagged for human review.

## Stack

- `scikit-learn` — TF-IDF, LinearSVC, CalibratedClassifierCV, StratifiedKFold
- `pandas` / `numpy` — data handling
- No GPU required — runs on any machine

## How to Run

```bash
git clone https://github.com/geovime1977/nlp-ticket-classifier
cd nlp-ticket-classifier
pip install -r requirements.txt
python nlp_ticket_classification.py
```

## Production Extensions

- **Multilingual BERT** (`neuralmind/bert-base-portuguese-cased`) for higher accuracy
- **Active learning** — low-confidence tickets go to human queue, confirmed labels retrain model
- **Hierarchical labels** — first level (5 categories) + second level (e.g. `bug/mobile`, `bug/api`)
- **MLflow tracking** — F1 per category tracked per retrain to detect drift
- **Spark Structured Streaming** — classify tickets in real-time with model served from MLflow

## Exemplos de Uso

### Instalação
```bash
uv venv && uv pip install -r requirements.txt
```

### Executar
```bash
# veja o README ou os arquivos principais do projeto
```

### Benchmark
<!-- TODO: adicionar métricas de desempenho -->

### Caso Real
<!-- TODO: adicionar caso real de aplicação -->
