# ML Project

This is a simple machine learning project built around the Iris dataset. It's intended as a portfolio piece for interviews and demonstrates a minimal pipeline including data loading, model training, evaluation, and testing.

## Structure

```
ml_project/
├── data/               # placeholder for datasets
├── notebooks/          # Jupyter notebooks for exploration
├── src/                # Python package
│   ├── data_loader.py  # utilities for loading data
│   ├── model.py        # model definitions and pipelines
│   ├── train.py        # training script
│   ├── evaluate.py     # evaluation script
│   └── __init__.py     # package marker
├── tests/              # unit tests
│   ├── test_data_loader.py
│   └── test_model.py
└── requirements.txt    # dependencies
```

## Usage

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train a model**
   ```bash
   python -m ml_project.src.train --output model.pkl --model random_forest
   ```

3. **Evaluate the model**
   ```bash
   python -m ml_project.src.evaluate model.pkl
   ```

4. **Run tests**
   ```bash
   pytest ml_project/tests
   ```

5. **Open notebook**
   `ml_project/notebooks/iris_pipeline.ipynb` contains exploratory analysis and examples.
