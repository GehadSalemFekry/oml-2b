# OML Project - 2B

Diffractive Optical Neural Network (ONN) for MNIST digit classification, built for the MOCS-2B project in the Optical Machine Learning course with Prof. Dr. Mario Chemnitz.

The light field of an input image is propagated through an optical setup — free-space propagation (Angular Spectrum Method), a trainable diffractive layer (amplitude/phase SLM), and a lens (FFT) — and the detected intensity is used for classification. All physics is simulated numerically with PyTorch, so the whole model trains end-to-end via backpropagation.

## Structure

```
src/
  onn.py                Core optical components and training loops
                          - AngularSpectrumPropagation (ASM)
                          - DiffractiveLayer (trainable amplitude/phase SLM)
                          - OpticalNetwork (full optical pipeline)
                          - PhyLLTrainer / train_phyll / evaluate_network
  experiments.py        run_experiment + grid_search on top of src.onn
  baseline.py           Classical ML baselines (logistic regression on MNIST)
  baseline_v2.py        Manual Logistic Regression implementation matching the scikit-learn model
  onn_3class.py         Extensions for the 3-class (1, 4, 7) problem

requirements.txt        Python dependencies
notebook.ipynb          Main workflow notebook (binary classification)
notebook_3class.ipynb   3-class (1, 4, 7) workflow notebook
experiments.ipynb       Grid search / experiment notebook
```

## Installation

```
pip install -r requirements.txt
```

Dependencies: `numpy`, `matplotlib`, `torch`, `torchvision`, `tqdm`, `scikit-learn`, `seaborn`.

## Usage

Notebooks (`notebook.ipynb`, `notebook_3class.ipynb`, `experiments.ipynb`) show the full workflow: data loading, training, evaluation, and experiment grid search. 