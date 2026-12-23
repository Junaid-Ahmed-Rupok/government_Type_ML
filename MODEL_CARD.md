# Model card: government type classifier 2.0.0

**Author:** Sarder Junaid Ahmed. **License:** MIT.

## Model

XGBoost with 400 trees of depth 2, on 24 country-level indicators. It returns seven class probabilities, a conformal prediction set at the 90% level, a balanced single choice and SHAP contributions. The files are `models/model.json` and `models/metadata.json`. Neither is a pickle, so loading them runs no code.

## Intended use

Teaching, portfolio review and research on calibrated classification with rare classes.

**Not for** labelling, ranking or making decisions about real countries.

## Data

There are 15,000 profiles, 38 indicators and 7 labels. The table has no country names or years, and there are far more rows than countries. Many indicators look like bell curves cut off at their limits. It is therefore best treated as **simulated**. The generating process isn't documented.

| Split | Rows | Used for |
|---|---|---|
| Training | 9,000 | Model choice by cross-validation, final fit, balanced weights |
| Calibration | 3,000 | Conformal thresholds |
| Test | 3,000 | Final report |

## Results on the test split

| Regime | Rows | Recall, most likely | Recall, balanced | Set coverage | Mean set size |
|---|---|---|---|---|---|
| Autocracy | 611 | 89% | 71% | 91% | 2.2 |
| Democracy | 1,030 | 100% | 100% | 100% | 1.0 |
| Hybrid | 758 | 96% | 95% | 96% | 1.2 |
| Military | 126 | 12% | 38% | 87% | 2.4 |
| Monarchy | 175 | 71% | 81% | 93% | 1.5 |
| Communist | 237 | 66% | 62% | 90% | 2.4 |
| Theocracy | 63 | 2% | 43% | 92% | 2.7 |

Expected calibration error is 0.020 and log loss is 0.362.

## Limitations

- **Overlapping classes.** Military and theocratic profiles overlap heavily with autocracy. Expect a set of two or three regimes for them, not one confident answer.
- **Related inputs.** Indices such as the democracy score partly encode the label. The [ablation](README.md#what-carries-the-signal) measures how much rests on them.
- **Small test groups.** Theocracy has only 63 test rows, so its figures are uncertain by several points.
- **Exchangeability.** The coverage guarantee holds only for data that resembles the calibration split. Real countries may not.
- **Not causal.** SHAP values explain the model, not politics.
