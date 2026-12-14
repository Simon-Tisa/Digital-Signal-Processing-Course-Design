# Speech command recognition with MFCCs and a PyTorch MLP

**Digital signal processing course project** · Zhongguo Cai · [Results](#what-the-classifier-heard) · [Signal analysis](#from-waveform-to-features) · [Run the experiment](#run-the-experiment)

How much information about a spoken word survives when the order of its sounds is discarded? I summarized each one-second clip with 52 numbers and trained a multilayer perceptron (MLP) to recognize **yes**, **no**, **up**, **down**, **stop** and **go**.

![A one-second clip at 16 kHz becomes 13 MFCCs per frame, then 52 summary statistics, two hidden layers and six class scores.](docs/speech-pipeline.svg)

## What the classifier heard

The model recognized **117 of 180 test clips (65.0%)**. It identified 28 of 30 examples of *yes*, but only 9 of 30 examples of *go*. In fact, it predicted *no* for *go* more often than it got *go* right.

| Test predictions by class | Recall by command |
| :---: | :--- |
| [![Confusion matrix with true labels in rows and predictions in columns. Eleven go clips were classified as no.](outputs/figures/confusion_matrix.png)](outputs/figures/confusion_matrix.png) | **yes** · 28/30 · 93.3%<br>**no** · 15/30 · 50.0%<br>**up** · 23/30 · 76.7%<br>**down** · 17/30 · 56.7%<br>**stop** · 25/30 · 83.3%<br>**go** · 9/30 · 30.0% |

[Classification report](outputs/tables/classification_report.csv) · [Run metrics](outputs/tables/metrics_summary.csv) · [Training history](outputs/tables/training_history.csv)

### How to interpret this score

I used 200 clips per class from Mini Speech Commands. The [split](outputs/tables/data_split.csv) is stratified by command at the **clip level** (840 training, 180 validation and 180 test clips, seed 42).

Of the 121 distinct speaker IDs in the test set, 105 also appear in the training set. Those IDs account for 161 test clips. This score measures performance on held-out recordings. Evaluating generalization to new voices would require holding out entire speakers.

## From waveform to features

Each recording is resampled to 16 kHz and padded or trimmed to one second. The six waveforms show how the timing and duration of speech vary within that fixed window.

[![Six waveform examples from the Mini Speech Commands dataset, one per class](outputs/figures/waveforms_6_classes.png)](outputs/figures/waveforms_6_classes.png)

| Short-time Fourier transform | Mel-frequency cepstral coefficients |
| :---: | :---: |
| ![STFT spectrogram of the spoken word yes](outputs/figures/stft_spectrogram_example.png) | ![Thirteen MFCCs across time for the word yes](outputs/figures/mfcc_example.png) |

The spectrogram shows how energy changes across frequencies during *yes*. The [feature extractor](src/feature_extraction.py) computes 13 MFCCs per frame using 40 mel bands, a 25 ms Hann window and a 10 ms hop. It takes the mean, standard deviation, maximum and minimum of each coefficient across time.

That pooling step keeps the range and distribution of each coefficient but loses the order of frames. A useful follow-up would be to compare scores after pooling the first and second halves separately.

The [classifier](src/model.py) maps 52 inputs through two hidden layers (128 and 64 units), each with ReLU and 30% dropout. It outputs six logits. Training uses cross-entropy loss and prediction takes the index of the largest logit.

<details>
<summary>Frequency spectra and training curves</summary>

![FFT magnitude spectra of all six commands](outputs/figures/fft_6_classes.png)

| Accuracy | Loss |
| :---: | :---: |
| ![Training and validation accuracy](outputs/figures/training_accuracy.png) | ![Training and validation loss](outputs/figures/training_loss.png) |

</details>

## Run the experiment

Run these commands from the repository root in an activated Python environment.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The full run checks or downloads the dataset, creates the figures, trains the classifier and evaluates it on the test split. It writes to `outputs/`, including the saved checkpoint and metrics. Use a separate checkout to preserve the original files.

To run individual stages, use the commands below. If you only need to evaluate the saved checkpoint, you can skip the training command.

```bash
python -m src.download_data
python -m src.train
python -m src.evaluate
```

- **Data.** The downloader extracts the six class folders under `data/speech_commands/`. For manual setup, download the [Mini Speech Commands ZIP](https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip) and place the class folders there.
- **Split paths.** CSV entries use `class/filename.wav` relative to that folder. Both training and evaluation also recognize older manifests that contain absolute paths ending in `speech_commands/class/filename.wav`.
- **Caching.** Training reuses feature arrays in `outputs/features/`. Move existing `.npz` files aside before changing the split or feature settings so the next run rebuilds them. Standalone evaluation re-extracts features directly from the WAV files.

[Configuration](config.py) · [Data loader](src/data_loader.py) · [Training](src/train.py) · [Evaluation](src/evaluate.py)

<details>
<summary>Directory structure and output files</summary>

### Repository layout

```text
Digital-Signal-Processing-Course-Design/
├── README.md
├── requirements.txt
├── run_all.py
├── config.py
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── data_loader.py
│   ├── split_paths.py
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

### Outputs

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

</details>
