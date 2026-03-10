# Signal Anomaly Detection using Machine Learning

This project demonstrates anomaly detection in synthetic time-series signals using Python and machine learning.

The signals are sinusoidal waves with noise where several types of anomalies are injected.

## Types of anomalies

The dataset includes multiple anomaly types:

- spike
- drift
- amplitude change
- dropout

## Feature Extraction

For each signal the following statistical features are extracted:

- mean
- standard deviation
- RMS
- max value
- min value
- peak-to-peak amplitude
- signal energy
- crest factor

These features are used as input for machine learning models.

## Machine Learning Models

The following models are trained and compared:

- Support Vector Machine (SVM)
- Random Forest
- Isolation Forest

## Signal Processing

Envelope detection is applied using the **Hilbert transform** to highlight anomalies in the signals.

## Example Visualizations

The project generates visualizations such as:

- anomaly examples
- feature importance
- extracted feature table
- envelope detection

## Installation

Install the required packages:
# Signal Anomaly Detection using Machine Learning

This project demonstrates anomaly detection in synthetic time-series signals using Python and machine learning.

The signals are sinusoidal waves with noise where several types of anomalies are injected.

## Types of anomalies

The dataset includes multiple anomaly types:

- spike
- drift
- amplitude change
- dropout

## Feature Extraction

For each signal the following statistical features are extracted:

- mean
- standard deviation
- RMS
- max value
- min value
- peak-to-peak amplitude
- signal energy
- crest factor

These features are used as input for machine learning models.

## Machine Learning Models

The following models are trained and compared:

- Support Vector Machine (SVM)
- Random Forest
- Isolation Forest

## Signal Processing

Envelope detection is applied using the **Hilbert transform** to highlight anomalies in the signals.

## Example Visualizations

The project generates visualizations such as:

- anomaly examples
- feature importance
- extracted feature table
- envelope detection

## Installation

Install the required packages:
```pip install -r requirements.txt```

## Run

```python main.py```
