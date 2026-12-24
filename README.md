# Transaction Anomaly Detection

A Python machine-learning project that finds unusual financial transactions using two unsupervised anomaly-detection methods: **DBSCAN** and **Isolation Forest**.

The project reads transaction data from a CSV file, scales the features, runs both models, prints the transactions flagged by each model, and saves a scatter plot showing the DBSCAN results.

## What this project does

- Loads transaction records from `data/transactions.csv`.
- Uses four features for every transaction:
  - `amount` — transaction amount
  - `time_of_day` — hour of the transaction
  - `location_id` — numeric location code
  - `merchant_type` — numeric merchant category code
- Scales all features with `StandardScaler`, so large amounts do not completely dominate the smaller time, location, and merchant values.
- Detects unusual transactions with DBSCAN.
- Detects unusual transactions again with Isolation Forest.
- Prints the flagged transactions from both models.
- Saves a plot of normal and DBSCAN-flagged transactions to `outputs/transaction_anomalies.png`.

## Dataset

The included sample dataset contains **67 transactions**. Most transactions have relatively small amounts and common location/merchant codes. The final six records look intentionally unusual: they have uncommon location and merchant codes, unusual hours, and mostly very large amounts.

The dataset does not contain a fraud or anomaly label column. Because of that, this project demonstrates unsupervised anomaly detection rather than measuring accuracy against known fraud cases.

## How it works

### 1. Feature scaling

The script selects the four numeric columns and applies `StandardScaler`. Scaling puts the features on comparable ranges before the models calculate distances or isolation paths.

### 2. DBSCAN

DBSCAN groups transactions that are close to each other in the scaled feature space. Transactions that do not belong to a sufficiently dense group are labelled as noise and treated as anomalies.

Current settings:

```python
DBSCAN(eps=0.9, min_samples=4)
```

In DBSCAN output, a cluster label of `-1` means the transaction was classified as noise/anomalous.

### 3. Isolation Forest

Isolation Forest builds random decision trees and measures how easily each transaction can be separated from the others. Unusual transactions usually require fewer splits to isolate.

Current settings:

```python
IsolationForest(contamination=0.1, random_state=42)
```

The `contamination=0.1` setting tells the model to expect approximately 10% of the transactions to be anomalous. A prediction of `-1` means anomalous, while `1` means normal.

### 4. Visualization

The script creates a scatter plot using:

- Transaction amount on the x-axis
- Time of day on the y-axis
- Blue circles for transactions DBSCAN considers normal
- Red X markers for transactions DBSCAN flags as anomalies

![DBSCAN transaction anomalies](outputs/transaction_anomalies.png)

## Results on the included dataset

| Model | Flagged transactions |
| --- | ---: |
| DBSCAN | 2 |
| Isolation Forest | 7 |

Isolation Forest flags all six intentionally unusual-looking transactions, plus one smaller transaction of `23.10` at hour `9`.

DBSCAN flags only these two transactions:

| Amount | Time of day | Location ID | Merchant type |
| ---: | ---: | ---: | ---: |
| 120.00 | 4 | 8 | 4 |
| 9800.00 | 23 | 9 | 4 |

The other very large transactions are close enough to one another in the scaled feature space to form a DBSCAN group under the current `eps=0.9` and `min_samples=4` settings, so DBSCAN does not label them as noise. This shows why comparing more than one anomaly-detection method is useful: the models define “unusual” in different ways.

## Setup

Clone the repository and enter the project folder:

```bash
git clone https://github.com/softdevnoman/transaction-anomaly-detection.git
cd transaction-anomaly-detection
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib
```

## Usage

Run the script from the project folder:

```bash
python transaction_anomaly_detection.py
```

The script prints:

- The first five rows of the dataset
- The number and details of DBSCAN anomalies
- The number and details of Isolation Forest anomalies
- The path of the saved plot

The generated plot is saved as:

```text
outputs/transaction_anomalies.png
```

## Project structure

```text
transaction-anomaly-detection/
├── data/
│   └── transactions.csv
├── outputs/
│   └── transaction_anomalies.png
└── transaction_anomaly_detection.py
```

## Limitations and possible improvements

- The included dataset is small and appears designed for demonstration.
- There are no ground-truth labels, so precision, recall, and F1-score cannot be calculated yet.
- `location_id` and `merchant_type` are category codes, but the current script treats their numeric differences as distances. One-hot encoding or embeddings could represent them more accurately.
- `time_of_day` is treated as a straight number, although hour `23` and hour `0` are actually close in time. Cyclical sine/cosine encoding could improve this.
- DBSCAN results are sensitive to `eps` and `min_samples`; these values should be tuned for a larger real dataset.
- Isolation Forest depends on the chosen contamination rate. The current value assumes roughly 10% anomalies.
- An anomaly is not automatically fraud. Flagged transactions should be reviewed or combined with additional rules and labelled historical data before being used in a real payment system.
- Future versions could save model predictions to CSV, compare more models, add evaluation metrics, and expose the detector through an API or dashboard.
