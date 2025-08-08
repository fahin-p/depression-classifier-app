# Depression Severity Classifier with Explainable AI

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/fahin-one/depression-classifier)

This project is an interactive tool for classifying the severity of depression from text. It uses a fine-tuned **RoBERTa** model to achieve high accuracy and integrates **LIME (Local Interpretable Model-agnostic Explanations)** to explain *why* a prediction was made.

<img src="demo.gif" alt="Depression Classifier Demo" width="600">

## Features
* **Multi-Class Classification:** Categorizes text into one of four levels: `no depression`, `moderate`, `severe`, or `suicidal`.
* **Explainable AI (XAI):** Uses LIME to highlight the key words that influenced the model's prediction.
* **Interactive Interface:** A simple and intuitive web UI built with Gradio for live demonstrations.

## Tech Stack & Key Tools
* **Model:** RoBERTa (`roberta-base`)
* **Framework:** PyTorch
* **Core Libraries:** Hugging Face Transformers, Scikit-learn, Pandas
* **Explainable AI:** LIME
* **Web Interface:** Gradio
* **Deployment:** Hugging Face Spaces

## Installation & Local Usage
To run this project locally, follow these steps:

1.  Clone the repository:
    ```bash
    git clone [https://github.com/fahin-p/depression-classifier-app.git](https://github.com/fahin-p/depression-classifier-app.git)
    ```
2.  Navigate to the project directory:
    ```bash
    cd depression-classifier-app
    ```
3.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4.  Run the Gradio application:
    ```bash
    python app.py
    ```