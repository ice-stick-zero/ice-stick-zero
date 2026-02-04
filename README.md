# MLP Beer Parameter Prediction

This project implements a Multi-Layer Perceptron (MLP) neural network to predict beer fermentation parameters based on input features like alcohol content, bitterness, and color.

## Features

- **Multi-parameter prediction**: Can predict different beer parameters (Fermentation Time, Temperature, pH Level, Gravity) by simply changing a configuration variable
- **Deep neural network**: Uses a 7-layer MLP architecture with ReLU activation functions
- **Data preprocessing**: Includes automatic normalization of input features and target values
- **PyTorch-based**: Built using PyTorch for efficient deep learning implementation
- **Model persistence**: Saves trained models and scalers for later use

## Architecture

The MLP model consists of:
- Input layer: 3 features (Alcohol Content, Bitterness, Color)
- Hidden layers: 7 layers with sizes [30, 300, 1000, 3000, 1000, 300, 30]
- Output layer: 1 predicted value
- Activation: ReLU between hidden layers

## Usage

1. Set the target parameter by modifying the `Y_PARAM` variable in the script:
   ```python
   Y_PARAM = 'Gravity'  # Options: 'Fermentation_Time', 'Temperature', 'pH_Level', 'Gravity'
   ```

2. Organize your data in the following structure:
   ```
   train/
   └── [Y_PARAM]/
       ├── data1.csv
       ├── data2.csv
       └── ...
   ```

3. Run the training script:
   ```bash
   python MLP_test.py
   ```

## Data Format

Input CSV files should contain the following columns:
- `Alcohol_Content`
- `Bitterness` 
- `Color`
- Target column (based on `Y_PARAM` setting)

## Output

The system generates:
- Trained model saved as `model/mlp_model.pth`
- Input scaler saved as `model/scaler_X.pkl`
- Output scaler saved as `model/scaler_y.pkl`
- Training loss visualization in `result/`
- Test results and MSE in `result/` directory

## Dependencies

- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## File Structure

```
.
├── MLP_test.py          # Main training and testing script
├── model/               # Model weights and scalers
│   ├── mlp_model.pth
│   ├── scaler_X.pkl
│   └── scaler_y.pkl
└── result/              # Training logs and visualizations
    ├── normalization_preview.csv
    └── various output files
```