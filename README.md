# CIFAR-10 classification with a wide CNN

How far can a simple stack of convolutional blocks go on 32 × 32 images? This notebook trains a ten-class classifier from scratch and inspects a batch before fitting.

[Open the notebook](experiment.ipynb) · [Dependencies](requirements.txt)

## Current evaluation · December 31, 2026

The saved AI Studio ONNX model correctly classified **9,074/10,000 official test images (90.74%)**, with macro F1 **0.9075**. No exact RGB matches were found between the official training and test partitions. The historical original training notebook monitored this test set during training, so the score is not an independent performance estimate. This rerun reproduces the saved checkpoint on previously evaluated data; the complete original 30-epoch training run remains incomplete.

[Evaluation details and limitations](reports/current-evaluation/EVALUATION.md) · [Aggregate metrics](reports/current-evaluation/evaluation.json)

## Model and evaluation

| Stage | Output shape per image |
| --- | --- |
| Four convolution, batch normalization, ReLU and pooling stages | 128 × 16 × 16 → 256 × 8 × 8 → 512 × 4 × 4 → 1024 × 2 × 2 |
| Flatten, dense layer, ReLU and dropout | 512 |
| Classification head | 10 logits |

The original notebook was titled `lenet`. Its implementation uses a custom `WiderCNN` architecture. The final block has 1,024 channels, so a GPU is useful even at this image size.

A stratified 10% of the official training set is held out for model selection. Random crops and horizontal flips affect training images only. SGD uses momentum and cosine learning-rate decay. The final cell evaluates the selected weights on the official test set.

## Data preparation

Use [CIFAR-10 from the University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html). The default reads an existing Python-format copy from `data/cifar-10-batches-py/`. For the first run, set `DOWNLOAD = True` to let torchvision fetch and check the archive. Later runs can use `False`.

## Run the experiment

Start in the repository root with Python 3.11 or 3.12. Create an isolated environment with `python -m venv .venv`, then activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab experiment.ipynb
```

The default is 30 epochs with batches of 32. Set `EPOCHS = 1` for a shorter pass. Lower `BATCH` if memory is limited. The best validation weights are written to `runs/wider-cnn.pt`.

Use **Restart Kernel and Run All Cells** after changing settings. The notebook seeds the split and training process with 42. Results may vary with hardware and PyTorch builds. Only local outputs appear in `runs/`. Copy the checkpoint before repeating the same run if you want to keep it.

## Local image demo

Train the notebook first, then run these commands from the project root.

~~~bash
python -m pip install -r requirements-app.txt
python app.py
~~~

The Gradio app uses the notebook checkpoint on CPU and binds only to localhost. It shows the three highest scores. These scores are uncalibrated. Only load weights you trust.

For the original deployment weights, use `python app.py --weights lenet_weights.pth`. The legacy file contains the same wide CNN architecture despite its filename. No model files are distributed with this project.

## Offline checks

Run `python -m unittest discover -s . -v` with the notebook dependencies installed. One test uses generated examples to run a training batch, reload the checkpoint and compare the demo scores to the notebook output. A second test checks that a missing checkpoint stops inference. These checks run without downloading the CIFAR-10 dataset.

## Provenance and limits

Adapted from the Kaggle notebooks by `omarmohamedfathy` ([`lenet`](https://www.kaggle.com/code/omarmohamedfathy/lenet)). Access to an original notebook may require permission. Dataset files and trained weights are not distributed in this repository.

**Verification.** A short CPU run with synthetic examples and reduced settings checked training, checkpoint restoration and evaluation using Python 3.12 and PyTorch 2.13. The original local checkpoint also returned ten finite scores summing to one for each of four JPEG examples, and the Gradio page loaded on localhost. Those checks cover execution only. The saved checkpoint now has the full official-test inference evaluation linked above; the complete original training run has not been reproduced.
