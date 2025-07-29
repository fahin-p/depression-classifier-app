import gradio as gr
import torch
import numpy as np
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from lime.lime_text import LimeTextExplainer

# --- Load Saved Model and Tokenizer ---
MODEL_PATH = './roberta-depression-classifier/'
tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval() # Set model to evaluation mode

# --- Define Labels and Explainer ---
CLASS_NAMES = ['no depression', 'moderate depression', 'severe depression', 'suicidal']
explainer = LimeTextExplainer(class_names=CLASS_NAMES)

# --- Create a Prediction Function for LIME ---
def predictor(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
    # Convert logits to probabilities
    probs = torch.nn.functional.softmax(logits, dim=-1).detach().numpy()
    return probs

# --- Main Function for Gradio Interface ---
def classify_and_explain(text):
    # Get prediction probabilities
    prediction_probs = predictor([text])[0]
    # Get the index of the highest probability
    prediction_index = np.argmax(prediction_probs)
    
    # Generate LIME explanation for the top predicted class
    explanation = explainer.explain_instance(
        text, 
        predictor, 
        num_features=10, # Show top 10 most influential words
        labels=(prediction_index,)
    )
    
    # Format the explanation for Gradio's HighlightedText component
    highlighted_words = explanation.as_list(label=prediction_index)
    
    return {CLASS_NAMES[i]: float(prob) for i, prob in enumerate(prediction_probs)}, highlighted_words

# --- Create and Launch the Gradio Interface ---
iface = gr.Interface(
    fn=classify_and_explain,
    inputs=gr.Textbox(lines=5, label="Enter Text for Analysis", placeholder="I've been feeling so alone and empty lately..."),
    outputs=[
        gr.Label(label="Prediction Probabilities"),
        gr.HighlightedText(
            label="Explanation (Word Importance)",
            color_map={"POS": "green", "NEG": "red"} # Words supporting/contradicting the prediction
        )
    ],
    title="🔬 RoBERTa Depression Severity Classifier & Explainer",
    description="This tool uses a fine-tuned RoBERTa model to classify text into four depression categories. It also uses LIME to highlight the words that most influenced the prediction.",
    examples=[["I have been feeling down and hopeless for weeks. Nothing brings me joy anymore."]]
)

if __name__ == "__main__":
    iface.launch()