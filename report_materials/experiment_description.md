# Experiment Description

Experiment name:

```text
Speech command classification based on MFCC features and an MLP neural network
```

This experiment uses six speech command classes: `yes`, `no`, `up`, `down`, `stop`, and `go`.

Each audio file is resampled to 16000 Hz and adjusted to 1 second. The experiment visualizes time-domain waveforms, FFT spectra, STFT spectrograms, and MFCC maps. The classifier input is a 52-dimensional feature vector built from 13 MFCC coefficients and four statistics: mean, standard deviation, maximum, and minimum.

The neural network is a PyTorch MLP:

```text
Linear(52, 128)
ReLU
Dropout(0.3)
Linear(128, 64)
ReLU
Dropout(0.3)
Linear(64, 6)
```

Training uses `torch.nn.CrossEntropyLoss` and Adam with a learning rate of 0.001. Prediction uses `torch.argmax(logits, dim=1)`.
