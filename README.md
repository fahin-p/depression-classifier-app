---
title: Depression Severity Classifier
emoji: 🧠
colorFrom: purple
colorTo: indigo
sdk: gradio
sdk_version: "3.48.0"
app_file: app.py
pinned: false
license: other
---


[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/fahin-one/depression-classifier)

<img src="demo.gif" alt="Depression Classifier Demo" width="600">
  
# Depression Severity Classifier with Explainable AI

This project is an interactive tool for classifying the severity of depression from text. It uses a fine-tuned **RoBERTa** model to achieve high accuracy and integrates **LIME (Local Interpretable Model-agnostic Explanations)** to explain *why* a prediction was made.

## How It Works
1.  Enter a piece of text into the input box.
2.  The model classifies the text into one of four categories: `no depression`, `moderate depression`, `severe depression`, or `suicidal`.
3.  The "Explanation" output highlights the words that most influenced the model's decision for the predicted category.

