# AlexNet on CIFAR-10

Implementation of the **AlexNet** architecture (Krizhevsky, Sutskever & Hinton,
2012) adapted to CIFAR-10, built with Keras 3 and structured as a complete AI
development cycle.

Course lab — Module 2, Lesson 3. Built using the VGG-16 lab as a template.

---

## What this delivers

An **untrained model instantiating the AlexNet architecture**, verified against
six explicit acceptance criteria.

The distinction matters: *architecture* is the blueprint, *model* is a concrete
instantiation of it, and *trained model* is that instantiation after fitting.
Training is deliberately out of scope (matching the VGG-16 lab format), so no
accuracy figure is claimed — only structural correctness, which is verified
programmatically.

| | |
|---|---|
| Parameters | 9,007,882 (3.7M convolutional, 5.3M dense) |
| Input | raw CIFAR-10, `(32, 32, 3)` uint8 |
| Internal resolution | 64×64 float32, via in-model preprocessing layers |
| Output | 10-class softmax |
| Acceptance criteria | 6 / 6 passed |

---

## Key finding

The reference implementation supplied with the assignment drives its feature map
to `(1, 1, 256)` before the `Flatten`. At that point the final three convolutions
operate on a single spatial position — they have no neighbourhood left to
convolve over, so their parameters are wasted.

Measuring the AlexNet skeleton across input sizes and strides showed **the cause
is the stride, not the input size**:

| Design | Pre-`Flatten` shape | Features |
|---|---|---|
| Reference implementation @64, conv1 stride 4 | `(1, 1, 256)` | 256 |
| AlexNet skeleton @32, conv1 stride 4 | `(1, 1, 256)` | 256 |
| AlexNet skeleton @32, conv1 stride 2 | `(2, 2, 256)` | 1,024 |
| AlexNet skeleton @32, conv1 stride 1 | `(4, 4, 256)` | 4,096 |
| AlexNet skeleton @64, conv1 stride 4 | `(2, 2, 256)` | 1,024 |
| **AlexNet skeleton @64, conv1 stride 2** | **`(4, 4, 256)`** | **4,096** |

Stride 4 collapses the map to 1×1 at *both* 32×32 and 64×64. Reducing conv1 to
stride 2 at a 64×64 operating resolution carries **4,096 features into the
classifier instead of 256** — a 16× richer representation, at no additional cost
in any layer that follows.

---

## Requirements

**Python 3.12 is required.** TensorFlow publishes no wheels for Python 3.13+, so
a 3.14 interpreter cannot run this notebook regardless of configuration.

| Package | Version |
|---|---|
| tensorflow | 2.21.0 |
| keras | 3.15.0 |
| numpy | 1.26.4 |
| matplotlib | 3.11.1 |
| ipykernel | 7.3.0 |
| jupyterlab | 4.6.2 |

`numpy` is pinned below 2.0 because TensorFlow 2.21 is built against the NumPy
1.x ABI; letting pip resolve NumPy 2.x causes import-time crashes.

---

## Setup

```powershell
# 1. Create a Python 3.12 virtual environment
py -3.12 -m venv .venv

# 2. Install pinned dependencies
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Register the environment as a Jupyter kernel
.venv\Scripts\python.exe -m ipykernel install --user --name alexnet --display-name "Python 3.12 (AlexNet)"
```

The notebook's `kernelspec` already points at the `alexnet` kernel, so it should
be selected automatically. If Jupyter falls back to another interpreter, switch
via **Kernel → Change Kernel → Python 3.12 (AlexNet)**.

### Running

```powershell
.venv\Scripts\python.exe -m jupyterlab
```

Then **Run → Run All Cells**. Or execute headlessly:

```powershell
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=alexnet "Module 2 Lesson 3 Jupyter Notebook Assignment (1).ipynb"
```

Note: invoke `nbconvert` directly rather than `jupyter nbconvert` — the `jupyter`
launcher resolves subcommands through the system `PATH` and may pick up a
different interpreter's installation.

### First run

`keras.datasets.cifar10.load_data()` downloads ~170 MB from the University of
Toronto on first call and caches it in `~/.keras/datasets/`. An internet
connection is needed once.

---

## Repository contents

```
.
├── Module 2 Lesson 3 Jupyter Notebook Assignment (1).ipynb   # the deliverable
├── requirements.txt                                          # pinned dependencies
├── README.md
└── .venv/                                                    # not tracked (1.8 GB)
```

---

## Notebook structure

The notebook follows the AI development cycle, one phase per section. Every
design decision records its alternatives and the reason it was chosen.

| Phase | Contents |
|---|---|
| **1 — Problem Definition** | Context, question, problem type, I/O contract, success metric, six acceptance criteria, constraints |
| **2 — Data Collection** | CIFAR-10 provenance, acquisition method, dataset card, class-balance verification, ethical considerations |
| **3 — Data Preparation** | Five decisions: operating resolution, where preprocessing lives, pixel rescaling, label encoding, validation split |
| **4 — Model Selection** | Architecture-vs-model terminology, candidate comparison by parameters-per-training-image, selection rationale |
| **5 — Implementation** | Layer-by-layer build, the paper's contributions, documented deviations, compilation |
| **6 — Verification** | Programmatic check of all six criteria, plus an end-to-end forward pass |
| **Conclusions** | What was delivered, limits of what can be claimed, next steps |

---

## Architecture

```
Input (32, 32, 3) uint8
  ├─ Resizing(64, 64)              →  (64, 64,   3)     in-model preprocessing
  ├─ Rescaling(1/255)              →  (64, 64,   3)
  ├─ Conv2D  96, 11×11, stride 2   →  (32, 32,  96)     ┐
  ├─ BatchNorm + MaxPool 3×3 s2    →  (16, 16,  96)     │
  ├─ Conv2D 256,  5×5              →  (16, 16, 256)     │ 5 convolutional
  ├─ BatchNorm + MaxPool 3×3 s2    →  ( 8,  8, 256)     │ layers
  ├─ Conv2D 384,  3×3 + BatchNorm  →  ( 8,  8, 384)     │
  ├─ Conv2D 384,  3×3 + BatchNorm  →  ( 8,  8, 384)     │
  ├─ Conv2D 256,  3×3 + BatchNorm  →  ( 8,  8, 256)     │
  ├─ MaxPool 3×3 s2                →  ( 4,  4, 256)     ┘
  ├─ Flatten                       →  (4096,)
  ├─ Dense 1024 + Dropout(0.5)     →  (1024,)           ┐
  ├─ Dense 1024 + Dropout(0.5)     →  (1024,)           │ 3 dense layers
  └─ Dense 10, softmax             →  (10,)             ┘
```

Pooling uses 3×3 windows with stride 2 — the window is wider than the step, so
successive windows overlap, as specified in the paper.

### Documented deviations from the 2012 paper

Every departure is deliberate and traceable to an earlier phase.

| Aspect | Original AlexNet | Here | Justification |
|---|---|---|---|
| Input resolution | 227×227×3 | 32×32×3 → 64×64 | CIFAR-10's native resolution |
| conv1 stride | 4 | **2** | stride 4 collapses the map to 1×1 |
| Normalization | Local Response Norm | `BatchNormalization` | LRN superseded (2015) |
| Dense width | 4096 | **1024** | 4096 puts 90% of parameters in dense layers |
| Output units | 1000 | 10 | CIFAR-10 has 10 classes |
| GPU split | 2 branches | single branch | 2012 hardware artifact, not architecture |

Filter counts (96, 256, 384, 384, 256), kernel sizes (11, 5, 3, 3, 3), pooling
geometry, and the 0.5 dropout rate are kept as published.

The dense-width choice follows from capacity analysis. Original AlexNet carried
~62M parameters over ~1.2M ImageNet images — about **52 parameters per training
image**. Against 45,000 CIFAR-10 images, a 4096-unit variant sits at 830; the
1024-unit variant at 200.

---

## Verification results

```
criterion                                           result  evidence
========================================================================================
1  Consumes raw CIFAR-10, preprocessing in-model    PASS    input (32,32,3), Resizing+Rescaling
2  10 outputs with softmax activation               PASS    Dense(10), activation=softmax
3  AlexNet pattern: 5 conv + 3 dense                PASS    5 Conv2D, 3 Dense
4  No spatial collapse before Flatten               PASS    pre-Flatten (4,4,256) -> 4096 features
5  ReLU + Dropout + normalization present           PASS    7 ReLU, 2 Dropout, 5 BatchNorm
6  Compiles with categorical_crossentropy           PASS    optimizer=adam, loss=categorical_crossentropy
========================================================================================
6/6 acceptance criteria satisfied
```

Criteria are asserted against the built model rather than read off the summary
table, so the verification cannot drift out of sync with the code.

The end-to-end forward pass returns near-uniform confidences (~0.10 across ten
classes) — the expected signature of random weights, and a direct demonstration
that the architecture is instantiated but has learned nothing.

---

## Scope and limitations

**No accuracy is reported.** Training is out of scope, so nothing is claimed
about predictive performance. What is verified is structural: layer counts,
tensor shapes, activation functions, loss compatibility, and a successful
forward pass.

**Upsampling adds no information.** Resizing 32×32 → 64×64 is bilinear
interpolation. It buys fidelity to AlexNet's design proportions — the first
convolution's kernel spans 17% of the image rather than 34% — not additional
signal. CIFAR-10's native resolution remains a hard ceiling.

**Data augmentation is excluded by scope**, not oversight. It acts only during
training and would be added as `RandomFlip` / `RandomTranslation` layers.

**GPU is unavailable on native Windows** for TensorFlow ≥ 2.11; everything runs
on CPU. Irrelevant here since nothing is trained, but relevant if the next steps
are attempted — WSL2 would be required for GPU acceleration.

---

## Next steps to complete the cycle

1. **Train** — `model.fit()` on the 45,000 / 5,000 split, monitoring validation
   loss for overfitting.
2. **Regularize** — add augmentation layers, which the parameters-per-image
   analysis suggests will be necessary.
3. **Evaluate** — measure accuracy on the untouched 10,000-image test set and
   build the confusion matrix specified in Phase 1, checking whether cat/dog and
   automobile/truck dominate the errors.

Steps 2 and 3 require `scikit-learn` (`confusion_matrix`,
`classification_report`), which is **not currently installed** — it is not needed
for the present deliverable.

---

## Reference

Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). *ImageNet Classification
with Deep Convolutional Neural Networks.* Advances in Neural Information
Processing Systems 25 (NeurIPS 2012).

CIFAR-10: Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny
Images.* University of Toronto. https://www.cs.toronto.edu/~kriz/cifar.html
