<p align="center">
  <img src="docs/images/hero.png" alt="Scatter plot of country profiles. Democracy forms a separate cluster, while autocracy and hybrid regimes overlap with four rarer types." width="100%">
</p>

# Government Type Classifier

[![CI](https://github.com/Junaid-Ahmed-Rupok/government_Type_ML/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaid-Ahmed-Rupok/government_Type_ML/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-257de0)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-00b894)](LICENSE)

This project predicts a country's government type from 24 indicators. When the evidence fits several regimes, it returns all of them instead of bluffing.

<p align="center">
  <img src="docs/images/demo.gif" alt="The web app: loading typical regimes and moving sliders updates the prediction, the plausible set and the main drivers live." width="90%">
</p>

## The finding

The model is 87% accurate, which sounds finished. But a third of the profiles are democracies, and those are trivially easy. Among theocracies, the most likely label is right **2%** of the time.

The usual remedy is a *prediction set*: a short list that contains the truth 90% of the time. Built the standard way, it keeps that promise on average and breaks it for the regimes that need it most.

![Coverage by regime. With one shared threshold, theocracy is covered 16% of the time and military 28%. With one threshold per regime they reach 92% and 87%.](docs/images/coverage.png)

Calibrating each regime separately raises coverage for theocracies from 16% to 92%, and for military regimes from 28% to 87%. The price is a longer list: 1.5 regimes on average instead of 1.1.

## Results

All figures come from 3,000 profiles that played no part in training, model choice or calibration.

| | Accuracy | Macro F1 (95% interval) | Theocracies found | Military found |
|---|---|---|---|---|
| Version 1 settings, same split | 85.4% | 0.62 (0.60 to 0.64) | 3% | 13% |
| **Version 2**, most likely regime | **86.7%** | 0.63 (0.61 to 0.65) | 2% | 12% |
| **Version 2**, balanced rule | 84.9% | **0.69 (0.66 to 0.71)** | **43%** | **38%** |

Macro F1 weighs all seven regimes equally, so ignoring the rare ones shows up in the score. The balanced rule re-weights the probabilities using training data only.

![Two confusion matrices. The balanced rule raises recall for theocracy from 2% to 43% and for military from 12% to 38%, while autocracy falls from 89% to 71%.](docs/images/confusion.png)

## Why it is hard

![Seven small scatter plots, one per regime. Democracy sits apart; military, communist and theocratic regimes fall inside the autocracy cluster.](docs/images/landscape.png)

Military and theocratic profiles sit on top of autocracies. Seven model families were compared and none separates them well, so the useful step was to report the ambiguity honestly.

## How it works

```mermaid
flowchart LR
    A[(15,000 profiles)] --> B{Schema checks}
    B --> C[Training 60%]
    B --> D[Calibration 20%]
    B --> E[Test 20%]
    C --> F[Cross-validation:<br/>tuning, benchmark,<br/>ablation, inputs]
    F --> G[XGBoost<br/>24 inputs]
    C --> G
    G --> H[Per-regime<br/>conformal thresholds]
    D --> H
    H --> I[Final report]
    E --> I
    H --> J[JSON model files]
    J --> K[Web app]
    J --> L[JSON API]
    J --> M[Command line]
```

| Decision | Reason |
|---|---|
| Choose the model on log loss, not accuracy | Prediction sets are only as good as the probabilities behind them |
| Three separate splits | Calibrating on training rows would make the sets falsely narrow |
| Rank inputs again inside every fold | Ranking on all rows first would leak validation data |
| Save the model as JSON | Loading a pickle can run arbitrary code |
| Reject bad input by field name | A silent default would still return a confident-looking answer |

### Model comparison

![Log loss and macro F1 for eight models. Tuned XGBoost has the lowest log loss; naive Bayes has a slightly higher macro F1 but much worse log loss.](docs/images/benchmark.png)

Gaussian naive Bayes edges ahead on macro F1 (0.63 against 0.62, within the error bars), but its probabilities are far less reliable.

### What carries the signal

![Accuracy with each input group alone and with it removed.](docs/images/ablation.png)

Indices such as the democracy score come close to defining the answer, so I tested the model without them. With the seven regime indices removed it still reaches 75%.

<details>
<summary><b>More: how many inputs are needed, and what drives each regime</b></summary>

![Log loss against number of inputs, flat from 24 onwards.](docs/images/feature_curve.png)

![Heatmap of mean absolute SHAP contribution for twelve inputs and seven regimes.](docs/images/drivers.png)

</details>

## Run it

```bash
git clone https://github.com/Junaid-Ahmed-Rupok/government_Type_ML
cd government_Type_ML
pip install -e .
govtype serve          # http://127.0.0.1:8000
```

Or with Docker:

```bash
docker build -t govtype . && docker run -p 8000:8000 govtype
```

### API

`POST /api/v1/predict` takes the 24 inputs as JSON. `GET /api/v1/profiles` returns a ready-made example for each regime:

```bash
curl -s localhost:8000/api/v1/profiles | python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['Military']))" \
  | curl -s localhost:8000/api/v1/predict -H 'Content-Type: application/json' -d @-
```

```json
{
  "most_likely": "Autocracy",
  "balanced_choice": "Military",
  "plausible": ["Autocracy", "Communist", "Military", "Theocracy"],
  "coverage": 0.9,
  "probabilities": {
    "Autocracy": 0.399,
    "Communist": 0.365,
    "Military": 0.1739,
    "Theocracy": 0.049,
    "Monarchy": 0.0102,
    "Hybrid": 0.0029,
    "Democracy": 0.0
  },
  "drivers": [
    {
      "feature": "rule_of_law_index",
      "label": "Rule of law",
      "contribution": 0.2239
    },
    {
      "feature": "electoral_process_score",
      "label": "Electoral process",
      "contribution": 0.1944
    }
  ]
}
```

(Two of the six drivers shown.) Even a textbook military profile looks most like an autocracy, and the answer says so. Invalid input returns status 422 with a reason for each field.

### Reproduce everything

```bash
make install
make reproduce   # rebuilds every number, model file and figure in about five minutes
make check test
```

## Project layout

```text
src/govtype/
  schema.py        classes, inputs, valid ranges
  data.py          cleaning, validation, splitting
  experiment.py    tuning, benchmark, ablation, input selection
  train.py         final fit, calibration, test report
  conformal.py     prediction sets with per-regime thresholds
  decision.py      balanced decision rule
  predictor.py     validated, explained inference
  figures.py       every chart on this page
  web/             Flask app and JSON API
tests/             data contract, statistics, API and command line
reports/           saved metrics behind every number here
```

## Limitations

The dataset has no country names or years and appears to be simulated. This is a demonstration of method, not a tool for judging real states. The [model card](MODEL_CARD.md) covers the rest.

## Author

**Sarder Junaid Ahmed**, researcher in causal and trustworthy machine learning.
[GitHub](https://github.com/Junaid-Ahmed-Rupok) · [LinkedIn](https://www.linkedin.com/in/sarder-junaid-ahmed-059b68240/) · [Portfolio](https://junaid-ahmed-rupok.github.io/My-World/) · [Email](mailto:junaidahmedrupok@gmail.com)

Released under the [MIT License](LICENSE).
