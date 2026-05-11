# Speech MFCC MLP Project（finished by CaiZhongguo_2026-5-6）

This project implements a speech command classification experiment:

```text
speech dataset
-> audio loading and preprocessing
-> time-domain waveform analysis
-> FFT frequency-domain analysis
-> STFT spectrogram analysis
-> MFCC feature extraction
-> MFCC statistical features + PyTorch MLP classification
-> result analysis
```

The experiment uses Python, PyTorch, MFCC statistical features, and an MLP classifier. It does not use TensorFlow, Keras, CNN, RNN, LSTM, or Transformer models.

## Dataset

The project uses six classes from the Mini Speech Commands dataset:

```text
yes, no, up, down, stop, go
```

Each audio clip is resampled to 16000 Hz, padded or truncated to 1 second, and converted into 52 features:

```text
13 MFCC coefficients x 4 statistics(mean, std, max, min) = 52
```

## Directory Structure

```text
speech_mfcc_mlp_project/
├── README.md
├── requirements.txt
├── run_all.py
├── config.py
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── visualization.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── data/
│   └── speech_commands/
├── outputs/
│   ├── figures/
│   ├── tables/
│   ├── models/
│   └── features/
└── report_materials/
    └── experiment_description.md
```

## Installation

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Download Data

Run:

```bash
python -m src.download_data
```

The script downloads `mini_speech_commands.zip` and extracts the six target class folders to:

```text
data/speech_commands/
```

If automatic download fails, manually download:

```text
https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip
```

Then extract the target class folders into `data/speech_commands/`.

## Run The Full Experiment

Run:

```bash
python run_all.py
```

This command downloads/checks data, creates analysis figures, trains the PyTorch MLP model, evaluates it, and saves all outputs.

## Run Individual Steps

Train:

```bash
python -m src.train
```

Evaluate a trained model:

```bash
python -m src.evaluate
```

## Outputs

Important generated files:

```text
outputs/figures/waveforms_6_classes.png
outputs/figures/fft_6_classes.png
outputs/figures/stft_spectrogram_example.png
outputs/figures/mfcc_example.png
outputs/figures/training_accuracy.png
outputs/figures/training_loss.png
outputs/figures/confusion_matrix.png
outputs/tables/data_split.csv
outputs/tables/training_history.csv
outputs/tables/classification_report.csv
outputs/tables/metrics_summary.csv
outputs/models/mlp_mfcc.pth
outputs/models/scaler.joblib
outputs/models/label_map.json
```

The model input is always a 52-dimensional MFCC statistical feature vector. The model output is six raw logits, trained with `torch.nn.CrossEntropyLoss`. Prediction uses `torch.argmax(logits, dim=1)`.
