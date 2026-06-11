# Tesla Stock Price Prediction

A deep learning project to predict Tesla (TSLA) stock prices using TensorFlow/Keras, with a web interface built using Streamlit.

## Project Structure

```
tesla-stock-prediction/
│
├── data/               # Raw and processed datasets
├── notebook/           # Jupyter notebooks for EDA and model experimentation
├── models/             # Saved trained models (e.g., .keras or .h5 files)
├── app/                # Streamlit web application code
├── report/             # Generated analysis reports and figures
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

## Setup Instructions

### 1. Prerequisites
- Python 3.8 or higher installed on your system.

### 2. VSCode Setup
1. Open Visual Studio Code.
2. Go to **File > Open Folder...** and select the `tesla-stock-prediction` folder.
3. It is recommended to install the following extensions:
   - **Python** (by Microsoft)
   - **Jupyter** (by Microsoft)

### 3. Virtual Environment Setup

Open the integrated terminal in VS Code (`Ctrl + \`` or `Cmd + \``) and run the following commands.

**Create the virtual environment:**
```powershell
python -m venv venv
```

**Activate the virtual environment:**
- On **Windows** (PowerShell):
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
  *(Note: If you get an Execution Policy error, run `Set-ExecutionPolicy Unrestricted -Scope CurrentUser` first)*
- On **macOS/Linux**:
  ```bash
  source venv/bin/activate
  ```

### 4. Install Dependencies
Once your virtual environment is activated (you should see `(venv)` in your terminal prompt), install the required libraries:
```powershell
pip install -r requirements.txt
```

### 5. Running the Application
To run the Streamlit app locally (after you have created it in the `app` folder):
```powershell
streamlit run app/main.py
```
