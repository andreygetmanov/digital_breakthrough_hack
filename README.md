# digital_breakthrough_hack

Hack 26.08-28.08

---

[![OSA-improved](https://img.shields.io/badge/improved%20by-OSA-yellow)](https://github.com/aimclub/OSA)

Built with:

![numpy](https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=NumPy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458.svg?style=flat&logo=pandas&logoColor=white)
![scipy](https://img.shields.io/badge/SciPy-8CAAE6.svg?style=flat&logo=SciPy&logoColor=white)

---

## Overview

A financial forecasting solution developed for a hackathon competition that predicts time series data across multiple datasets. It employs advanced ensemble techniques and adaptive pipelines to deliver accurate predictions while handling complex multivariate scenarios with exogenous variables, achieving top-3 results.

---

## Table of Contents

- [Core Features](#core-features)
- [Installation](#installation)
- [Contributing](#contributing)
- [Citation](#citation)

---

## Core Features

1. **Weighted Mean Squared Forecast Error (WMSFE) Metric**: Computes a scale-invariant evaluation metric for multi-series time series predictions by normalizing forecast errors using historical feature variance. Enables fair performance comparison across time series with different scales and volatility patterns.

2. **Quantile-Based Time Series Matching**: Identifies the most similar training time series to a test series by comparing quantile distributions across 6 segments. Uses cosine distance to find reference series with matching statistical characteristics for pipeline selection.

3. **Correlation-Based Time Series Selection**: Selects the most correlated training time series from the dataset to support multi-series forecasting analysis. Enables feature selection and model validation by identifying historically relevant patterns for prediction tasks.

4. **FEDOT Pipeline Integration**: Wraps FEDOT framework for automated time series forecasting with support for pipeline construction, training, fine-tuning, and prediction generation. Handles both univariate and multivariate forecasting scenarios.

5. **Meta-Forecasting (Univariate)**: Generates ensemble-based forecasts for time series without exogenous variables by leveraging pre-trained pipelines adapted to individual series characteristics. Includes pipeline fine-tuning with MAE loss function optimization.

6. **Exogenous Variable Forecasting (Multivariate)**: Constructs multimodal forecasting pipelines that integrate external time series data as additional predictive features. Combines primary time series with exogenous variables through ridge regression to improve prediction accuracy.

7. **Multi-Sheet Excel Data Handling**: Processes Excel files containing multiple sheets (Monthly and Quarterly) with automatic detection of exogenous variables. Applies appropriate forecasting strategies based on data characteristics and persists results in structured format.

8. **Forecast Horizon Detection**: Automatically determines the number of forecast steps for each time series column by counting 'Forecast' labels. Enables proper validation and structuring of multi-series predictions across varying forecast horizons.

9. **Pipeline Fine-Tuning**: Optimizes pre-trained forecasting pipelines for specific time series through iterative fine-tuning with MAE loss function. Improves prediction accuracy by adapting general models to individual series characteristics.

10. **Aggregated Forecast Quality Scoring**: Computes final aggregated forecast quality score across multiple datasets using sigmoid-based transformation of weighted mean squared errors. Produces normalized performance metrics suitable for multi-series forecast evaluation.

---

## Installation

Install digital_breakthrough_hack using one of the following methods:

**Build from source:**

1. Clone the digital_breakthrough_hack repository:

```sh
git clone https://github.com/andreygetmanov/digital_breakthrough_hack
```

2. Navigate to the project directory:

```sh
cd digital_breakthrough_hack
```

3. Install the project dependencies:

```sh
pip install -r requirements.txt
```

---

## Contributing

- **[Report Issues](https://github.com/andreygetmanov/digital_breakthrough_hack/issues)**: Submit bugs found or log feature requests for the project.

- **[Submit Pull Requests](https://github.com/andreygetmanov/digital_breakthrough_hack/tree/main/.github/CONTRIBUTING.md)**: To learn more about making a contribution to digital_breakthrough_hack.

---

## Citation

If you use this software, please cite it as below.

### APA format

```
andreygetnanov (2022). digital_breakthrough_hack repository [Computer software]. https://github.com/andreygetmanov/digital_breakthrough_hack
```

### BibTeX format

```bibtex
@misc{digital_breakthrough_hack,
    author = {andreygetmanov},
    title = {digital_breakthrough_hack repository},
    year = {2022},
    publisher = {github.com},
    journal = {github.com repository},
    howpublished = {\url{https://github.com/andreygetmanov/digital_breakthrough_hack.git}},
    url = {https://github.com/andreygetmanov/digital_breakthrough_hack.git}
}
```
