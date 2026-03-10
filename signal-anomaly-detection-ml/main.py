import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from scipy.signal import hilbert

np.random.seed(42)

def generate_signals(n_samples, length, fs, freq):
    t = np.arange(length) / fs

    signals = []
    labels = []
    anomaly_types = []

    for i in range(n_samples):
        signal_clean = np.sin(2 * np.pi * freq * t)
        noise = np.random.normal(0, 0.1, length)
        signal_noise = signal_clean + noise

        if i < n_samples // 2:
            signal_c = signal_noise
            label = 0
            anomaly_type = "normal"

        else:
            signal_c = signal_noise.copy()
            anomaly_type = np.random.choice(["spike", "drift", "amplitude", "dropout"])

            if anomaly_type == "spike":
                spike_index = np.random.randint(3, length - 3)
                signal_c[spike_index] += 3

            elif anomaly_type == "drift":
                drift = np.linspace(0, 1.5, length)
                signal_c = signal_c + drift

            elif anomaly_type == "amplitude":
                scale = np.random.uniform(1.8, 2.5)
                signal_c = scale * signal_clean + noise

            elif anomaly_type == "dropout":
                start = np.random.randint(20, length - 40)
                end = start + np.random.randint(10, 25)
                signal_c[start:end] = 0

            label = 1

        signals.append(signal_c)
        labels.append(label)
        anomaly_types.append(anomaly_type)

    return np.array(signals), np.array(labels), np.array(anomaly_types), t

length = 256
fs = 100
freq = 10
n_samples = 100
signals, labels, anomaly_types, t = generate_signals(n_samples, length, fs, freq)

print(signals.shape)
print(labels.shape)
print(labels[:10])
print(f'numar semnale normale {np.sum(labels == 0)}')
print(f'numar semnale anormale {np.sum(labels == 1)}')       

normal_index = np.where(labels == 0)[0][0]
anomaly_index = np.where(labels == 1)[0][0]

plt.figure(figsize = (10,6))
plt.subplot(2,2,1)
plt.plot(t, signals[normal_index])
plt.title('semnalul normal')
plt.xlabel('timp')
plt.ylabel('ampl')

plt.subplot(2,2,2)
plt.plot(t, signals[anomaly_index])
plt.title('semnal anormal')
plt.xlabel('timp')
plt.ylabel('ampl')
plt.tight_layout()
plt.show()

print("\nTipuri de anomalii generate:")
print(pd.Series(anomaly_types).value_counts())

spike_index = np.where(anomaly_types == "spike")[0][0]
drift_index = np.where(anomaly_types == "drift")[0][0]
amplitude_index = np.where(anomaly_types == "amplitude")[0][0]
dropout_index = np.where(anomaly_types == "dropout")[0][0]

plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.plot(t, signals[spike_index])
plt.title("Spike anomaly")
plt.xlabel("timp")
plt.ylabel("ampl")
plt.grid()

plt.subplot(2,2,2)
plt.plot(t, signals[drift_index])
plt.title("Drift anomaly")
plt.xlabel("timp")
plt.ylabel("ampl")
plt.grid()

plt.subplot(2,2,3)
plt.plot(t, signals[amplitude_index])
plt.title("Amplitude change anomaly")
plt.xlabel("timp")
plt.ylabel("ampl")
plt.grid()

plt.subplot(2,2,4)
plt.plot(t, signals[dropout_index])
plt.title("Dropout anomaly")
plt.xlabel("timp")
plt.ylabel("ampl")
plt.grid()

plt.tight_layout()
plt.savefig("anomaly_types_examples.png")
plt.show()

def extract_features(x):
    mean_val = np.mean(x)
    std_val = np.std(x)
    rms_val = np.sqrt(np.mean(x**2))
    max_val = np.max(x)
    min_val = np.min(x)
    ptp_val = np.ptp(x)
    energy_val = np.sum(x**2)
    crest_factor = np.max(np.abs(x))/(rms_val+ 1e-8)
    
    return[
        mean_val,
        std_val,
        rms_val,
        max_val,
        min_val,
        ptp_val,
        energy_val,
        crest_factor
    ]
    
X_features = []
for signal in signals:
    features = extract_features(signal)
    X_features.append(features)

X_features = np.array(X_features)

features = [
    "mean",
    "std",
    "rms",
    "max",
    "min",
    "ptp",
    "energy",
    "crest_factor"
]

df_features = pd.DataFrame(X_features, columns=features)
df_features["label"] = labels
print(df_features.head())

df_display = df_features.round(4)

plt.figure(figsize=(6,4))
plt.axis('off')

df_show = pd.concat(
    [df_display.head(10), df_display.tail(10)],
    axis=0
)

table = plt.table(
    cellText=df_show.values,
    colLabels=df_show.columns,
    rowLabels=df_show.index,   
    loc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1,1.5)

plt.tight_layout()
plt.savefig("feature_table.png", bbox_inches='tight')
plt.show()

print(X_features.shape)
print(X_features[0])


X = X_features
y = labels

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2,  random_state = 42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(X_train[0])
print(f'prima linie din X_train scaled {X_train_scaled[0]}')

svm_model = SVC(kernel='rbf', random_state=42)
svm_model.fit(X_train_scaled, y_train)

y_pred_svm = svm_model.predict(X_test_scaled)

print(y_pred_svm[:10])

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
print(y_pred_rf[:10])

svm_acc = accuracy_score(y_test, y_pred_svm)
print(svm_acc)
print(f'confusion matrix SVM: {confusion_matrix(y_test, y_pred_svm)}')
print(f'classification report{classification_report(y_test, y_pred_svm)}')

rf_acc = accuracy_score(y_test, y_pred_rf)
print(rf_acc)
print(f'confusion matrix RF: {confusion_matrix(y_test, y_pred_rf)}')
print(f'classification report RF: {classification_report(y_test, y_pred_rf)}')

importances = rf.feature_importances_

print("\nFeature importance Random Forest:")
for feature, importance in zip(features, importances):
    print(f"{feature}: {importance:.4f}")

plt.figure(figsize=(8,5))
plt.bar(features, importances)
plt.title("Feature Importance - Random Forest")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

iso_model = IsolationForest(contamination=0.5, random_state=42)
iso_model.fit(X_train)
y_pred_iso = iso_model.predict(X_test)
print(y_pred_iso[:10])

y_pred_iso = np.where(y_pred_iso == -1,1,0)
print(y_pred_iso[:10])

iso_acc = accuracy_score(y_test, y_pred_iso)
print(f'accuracy Isolation Forest: {iso_acc}') 
print(f'confusion matrix Isolation Forest: {confusion_matrix(y_test, y_pred_iso)}')
print(f'classification report Isolation Forest: \n{classification_report(y_test, y_pred_iso)}')

results = pd.DataFrame({
    "model": ["SVM", "Random Forest", "Isolation Forest"],
       "accuracy": [svm_acc, rf_acc, iso_acc]
})

print("\nRezultate finale:")
print(results)

print("\nMedia feature-urilor pe clase:")
print(df_features.groupby("label").mean())

#hilbert pentru toate anomaliile

signal_ex1 = signals[spike_index]
analytic_signal1 = hilbert(signal_ex1)
envelope1 = np.abs(analytic_signal1)

signal_ex2 = signals[drift_index]
analytic_signal2 = hilbert(signal_ex2)
envelope2 = np.abs(analytic_signal2)  

signal_ex3 = signals[amplitude_index]
analytic_signal3 = hilbert(signal_ex3)
envelope3 = np.abs(analytic_signal3)

signal_ex4 = signals[dropout_index]
analytic_signal4 = hilbert(signal_ex4)
envelope4 = np.abs(analytic_signal4)

plt.figure(figsize=(8,5))
plt.subplot(2,2,1)

plt.plot(t, signal_ex1)
plt.plot(t, envelope1, label = "envelope", color = 'red')
plt.title("envelope detection example")
plt.xlabel('time')
plt.ylabel('amplitude')

plt.subplot(2,2,2)
plt.plot(t, signal_ex2)
plt.plot(t, envelope2, label = "envelope", color = 'red')
plt.title("envelope detection example")
plt.xlabel('time')
plt.ylabel('amplitude')

plt.subplot(2,2,3)
plt.plot(t, signal_ex3) 
plt.plot(t, envelope3, label = "envelope", color = 'red')
plt.title("envelope detection example")
plt.xlabel('time')
plt.ylabel('amplitude') 

plt.subplot(2,2,4)
plt.plot(t, signal_ex4)
plt.plot(t, envelope4, label = "envelope", color = 'red')
plt.title("envelope detection example")
plt.xlabel('time')
plt.ylabel('amplitude')

plt.tight_layout()

plt.legend()
plt.savefig("envelope_all_anomalies.png")
plt.show()



