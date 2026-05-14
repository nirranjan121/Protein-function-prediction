# Protein Function Predictor

A modern, hybrid web application built with Flask for predicting the molecular function of proteins based on their sequence. The predictor uses a robust, three-tiered approach to maximize accuracy and reliability.

## 🚀 Features

- **Tiered Prediction Engine**:
  1. **Alignment Match**: High-confidence predictions based on sequence identity to known proteins.
  2. **PROSITE Motif Scanning**: Identifies functional domains using PROSITE patterns to infer function.
  3. **CNN Fallback**: A Convolutional Neural Network (CNN) model to predict Gene Ontology (GO) terms for uncharacterized sequences.
- **Modern UI**: Clean, responsive, and dynamic interface with a premium glassmorphism design and micro-animations.
- **Robust Validation**: Ensures inputs are valid FASTA formats and contain only valid amino acid characters, providing clear error feedback to users.

## 🛠️ Installation and Setup

### Prerequisites
- Python 3.8+
- Virtual environment (recommended)

### Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nirranjan121/Protein-function-prediction.git
   cd Protein-function-prediction
   ```

2. **Set up a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure Assets are Loaded:**
   Ensure the `saved_assets/` folder contains your trained `.h5` model, `.joblib` encoder, and `.csv` reference database.

5. **Run the Application:**
   ```bash
   python app.py
   ```
   Access the web app at `http://localhost:5000`.

## 🧪 Testing

To run the unit test suite verifying the input validation logic:

```bash
python -m unittest test_app.py
```

## 📄 Format Required

The tool expects standard **FASTA** format input:
```text
>ProteinName
MTEITAAMVKELRESTGAGMMDCKNALSETNGDFDKAVQLLREKGLGKAAKKADRLAAEG...
```

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.
