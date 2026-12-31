# CIFAR-10 evaluation update

On December 31, 2026, the saved AI Studio ONNX model correctly classified **9,074 of 10,000 official CIFAR-10 test images (90.74%)**. Macro F1 was **0.9075**. Its confusion matrix exactly matched the previous PyTorch checkpoint evaluation.

The test set contained 10,000 distinct RGB images, with **zero exact RGB matches** against the 50,000-image training partition. That check does not exclude near duplicates or every form of leakage.

The historical original training notebook monitored this official test set during training, so the score is not an independent performance estimate. This is a local rerun on a previously evaluated test set. It does not reproduce the complete original 30-epoch training experiment or establish an unseen-source result. The original training workflow remains incomplete.

See [aggregate metrics, confusion matrix and source/model fingerprints](evaluation.json). No images or weights are included.
