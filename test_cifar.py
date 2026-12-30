"""Use synthetic RGB images to exercise the notebook and Gradio predictor offline."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets

import app


class TinyImages(Dataset):
    def __init__(self, root, train, transform=None, download=False):
        self.classes = list(app.CLASSES)
        self.targets = list(range(10)) * (10 if train else 1)
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.transform(Image.new('RGB', (32, 32), (index, 70, 80))), self.targets[index]


class PipelineTests(unittest.TestCase):
    @patch.object(datasets, 'CIFAR10', TinyImages)
    def test_one_epoch_and_demo(self):
        torch.set_num_threads(1)
        notebook = Path(__file__).with_name('experiment.ipynb')
        cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']
        scope = {}
        with tempfile.TemporaryDirectory() as folder:
            for cell in cells:
                if cell['cell_type'] != 'code':
                    continue
                code = ''.join(cell['source']).replace("Path('runs')", 'Path(temp_dir)')
                scope['temp_dir'] = folder
                with patch.object(torch.cuda, 'is_available', return_value=False):
                    exec(compile(code, str(notebook), 'exec'), scope)
                if 'train_test_split(' in code:
                    self.assertTrue(set(scope['train_ids']).isdisjoint(scope['val_ids']))
                    self.assertEqual(len(scope['val_ids']), 10)
                    scope['EPOCHS'] = 1
                    for name in ('train_loader', 'val_loader', 'test_loader'):
                        subset = Subset(scope[name].dataset, range(4))
                        scope[name] = DataLoader(subset, batch_size=4)
            self.assertGreaterEqual(scope['best'], 0.0)
            predict = app.load_predictor(scope['checkpoint'])
            self.assertEqual(predict(None), {})
            image = Image.new('L', (100, 80), 50)
            scores = predict(image)
            self.assertEqual(tuple(scores), app.CLASSES)
            self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)
            with torch.inference_mode():
                expected = scope['model'](app.PREPROCESS(image.convert('RGB'))[None])[0].softmax(0)
            torch.testing.assert_close(torch.tensor(list(scores.values())), expected)

    def test_missing_weights(self):
        with self.assertRaises(FileNotFoundError):
            app.load_predictor('nonexistent-weights.pt')


if __name__ == '__main__':
    unittest.main()
