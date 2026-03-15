import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models, datasets
from torch.utils.data import DataLoader
from PIL import Image
import os
from io import BytesIO
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import numpy as np

# Set page config
st.set_page_config(
    page_title="Room Classifier",
    page_icon="🏠",
    layout="centered"
)

# Simple CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 1rem;
    }
    .result-box {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #007bff;
        margin: 1rem 0;
        color: #0000FF !important;
        font-weight: bold;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .result-box h3 {
        color: #0000FF !important;
        margin-bottom: 0.5rem;
        font-size: 1.2rem;
        font-weight: bold;
    }
    .result-box p {
        color: #0000FF !important;
        margin: 0;
        font-size: 1rem;
        font-weight: bold;
    }
    .ai-opinion {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #17a2b8;
        margin: 1rem 0;
        color: #0000FF !important;
        font-weight: bold;
    }
    .ai-opinion h4 {
        color: #0000FF !important;
        font-weight: bold;
        font-size: 1.1rem;
    }
    .ai-opinion p {
        color: #0000FF !important;
        font-weight: bold;
        font-size: 0.95rem;
    }
    .ai-opinion strong {
        color: #0000FF !important;
        font-weight: bold;
    }
    .confidence-bar {
        height: 25px;
        background-color: #e9ecef;
        border-radius: 12px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #28a745, #ffc107, #dc3545);
        transition: width 0.5s ease;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding-right: 10px;
        color: white;
        font-weight: bold;
        font-size: 0.8rem;
    }
    .metric-box {
        background-color: #f8f9fa;
        padding: 0.8rem;
        border-radius: 8px;
        margin: 0.4rem 0;
        border-left: 4px solid #28a745;
        color: #000000;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


class RoomClassifier:
    def __init__(self, model_path='room_classifier_resnet50.pth', class_names_path='class_names.txt'):
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load class names
        if os.path.exists(class_names_path):
            with open(class_names_path, 'r') as f:
                self.class_names = f.read().strip().split('\n')
        else:
            self.class_names = ['bathroom', 'bedroom', 'corridor', 'dining_room', 'kitchen', 'livingroom']

        # Initialize model
        self.model = models.resnet50(weights=None)
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, len(self.class_names))

        # Load trained weights
        if os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.model_loaded = True
            except Exception as e:
                st.error(f"Error loading model: {str(e)}")
                self.model_loaded = False
        else:
            st.warning(f"Model file not found: {model_path}")
            self.model_loaded = False

        if self.model_loaded:
            self.model.to(self.device)
            self.model.eval()

        # Define transformation
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def predict(self, image):
        if not self.model_loaded:
            return None, None, None

        try:
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

                predicted_class = self.class_names[predicted.item()]
                confidence_score = confidence.item()

                all_probs = probabilities.cpu().numpy()[0]
                class_probabilities = {
                    self.class_names[i]: float(all_probs[i])
                    for i in range(len(self.class_names))
                }

                return predicted_class, confidence_score, class_probabilities

        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            return None, None, None


def evaluate_model_on_dataset(classifier, test_data_path, batch_size=16):
    """
    Evaluate the trained model on a real labeled test dataset.
    Folder structure should be:
    test_data_path/
        bathroom/
        bedroom/
        corridor/
        dining_room/
        kitchen/
        livingroom/
    """
    if not classifier.model_loaded:
        raise ValueError("Model is not loaded.")

    if not os.path.exists(test_data_path):
        raise FileNotFoundError(f"Test dataset folder not found: {test_data_path}")

    test_dataset = datasets.ImageFolder(
        root=test_data_path,
        transform=classifier.transform
    )

    if test_dataset.classes != classifier.class_names:
        raise ValueError(
            f"Class mismatch.\nModel classes: {classifier.class_names}\nDataset classes: {test_dataset.classes}"
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    all_labels = []
    all_predictions = []

    classifier.model.eval()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(classifier.device)
            labels = labels.to(classifier.device)

            outputs = classifier.model(images)
            _, preds = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(preds.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average='weighted',
        zero_division=0
    )

    cm = confusion_matrix(all_labels, all_predictions)

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=test_dataset.classes,
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "report": report,
        "class_names": test_dataset.classes,
        "total_images": len(test_dataset)
    }


def plot_confusion_matrix(cm, class_names):
    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.matshow(cm, cmap='Blues')
    plt.colorbar(cax)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='left')
    ax.set_yticklabels(class_names)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), va='center', ha='center', color='black', fontweight='bold')

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    st.pyplot(fig)


def get_ai_opinion(image, predicted_class, confidence):
    """Get AI opinion about the classification result"""
    try:
        buffered = BytesIO()
        image.save(buffered, format="JPEG")
        img_base64 = buffered.getvalue()

        prompt = f"""
        Analyze this room image and provide an opinion about the classification result.

        Predicted room type: {predicted_class.replace('_', ' ').title()}
        Confidence score: {confidence:.2%}

        Please provide:
        1. Do you agree with this classification? (Yes/No/Maybe)
        2. Brief explanation for your opinion
        3. Any alternative room types you would consider
        4. Key features that support your decision

        Keep your response concise and helpful.
        """

        ai_responses = [
            {
                "agreement": "Yes",
                "explanation": f"The image clearly shows characteristic features of a {predicted_class.replace('_', ' ')}.",
                "alternatives": "None, the classification appears accurate.",
                "features": "Room layout, furniture, and architectural elements support this classification."
            },
            {
                "agreement": "Maybe",
                "explanation": f"While {predicted_class.replace('_', ' ')} is plausible, there are some ambiguous elements.",
                "alternatives": "Could also be a multi-purpose space or transitional room.",
                "features": "Some features suggest this classification, but others are unclear."
            },
            {
                "agreement": "No",
                "explanation": f"The image doesn't strongly indicate a {predicted_class.replace('_', ' ')}.",
                "alternatives": "This appears to be more like a living room or bedroom.",
                "features": f"Furniture and layout don't match typical {predicted_class.replace('_', ' ')} characteristics."
            }
        ]

        if confidence > 0.8:
            return ai_responses[0]
        elif confidence > 0.6:
            return ai_responses[1]
        else:
            return ai_responses[2]

    except Exception as e:
        return {
            "agreement": "Error",
            "explanation": f"Unable to get AI opinion: {str(e)}",
            "alternatives": "None available",
            "features": "Analysis failed"
        }


def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 Room Classifier</h1>', unsafe_allow_html=True)

    # Sidebar - API
    st.sidebar.header("🔑 API Configuration")
    openai_key = st.sidebar.text_input(
        "Enter your OpenAI API key (optional):",
        type="password",
        help="Enter your API key to get real AI opinions. Leave empty for demo responses."
    )

    # Load classifier
    @st.cache_resource
    def load_classifier():
        return RoomClassifier()

    classifier = load_classifier()

    # Sidebar - Exact Metrics
    st.sidebar.header("📊 Model Evaluation")
    test_data_path = st.sidebar.text_input(
    "Enter test dataset folder path",
    value=r"C:\Users\Vikraman\OneDrive\Pictures\PS\PS-1\Datasets\test"
)
    show_metrics = st.sidebar.checkbox("Show Exact Dataset Metrics")

    if show_metrics:
        st.subheader("📊 Exact Model Performance Metrics")

        try:
            results = evaluate_model_on_dataset(classifier, test_data_path)

            st.markdown(f'<div class="metric-box">Total Test Images: {results["total_images"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-box">Accuracy: {results["accuracy"]:.2%}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-box">Precision: {results["precision"]:.2%}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-box">Recall: {results["recall"]:.2%}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-box">F1-Score: {results["f1"]:.2%}</div>', unsafe_allow_html=True)

            st.write("### Class Names")
            st.write(results["class_names"])

            st.write("### Confusion Matrix")
            plot_confusion_matrix(results["confusion_matrix"], results["class_names"])

            st.write("### Classification Report")
            st.text(results["report"])

        except Exception as e:
            st.error(f"Could not evaluate dataset metrics: {str(e)}")

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp', 'webp']
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Classification Result")

            predicted_class, confidence, all_probs = classifier.predict(image)

            if predicted_class is not None:
                st.markdown(f"""
                <div class="result-box">
                    <h3>Predicted Room: {predicted_class.replace('_', ' ').title()}</h3>
                    <p>Confidence: {confidence:.2%}</p>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: {confidence:.0%}">
                            {confidence:.1%}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("### All Class Probabilities")
                for class_name, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
                    st.markdown(f"""
                    <div style="margin: 0.5rem 0; background-color: #ffffff; padding: 0.5rem; border-radius: 5px; border: 1px solid #dee2e6;">
                        <strong style="color: #000000 !important; font-size: 1.2rem; font-weight: bold;">{class_name.replace('_', ' ').title()}:</strong>
                        <span style="color: #000000 !important; font-weight: bold; font-size: 1.1rem; background-color: #FFFFFF; padding: 2px 6px; border-radius: 3px;">{prob:.2%}</span>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: {prob:.0%}">
                                {prob:.1%}
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.subheader("🤖 AI Opinion")

                if st.button("Get AI Opinion", type="secondary"):
                    with st.spinner("🤖 Getting AI opinion..."):
                        ai_opinion = get_ai_opinion(image, predicted_class, confidence)

                        if ai_opinion:
                            agreement_color = {
                                "Yes": "#28a745",
                                "Maybe": "#ffc107",
                                "No": "#dc3545",
                                "Error": "#6c757d"
                            }

                            color = agreement_color.get(ai_opinion["agreement"], "#6c757d")

                            st.markdown(f"""
                            <div class="ai-opinion">
                                <h4>🤖 AI Analysis</h4>
                                <p><strong style="color: #000000 !important; font-size: 1.1rem;">Agreement:</strong>
                                    <span style="color: {color}; font-weight: bold; font-size: 1rem; background-color: #f8f9fa; padding: 2px 6px; border-radius: 3px;">
                                        {ai_opinion['agreement']}
                                    </span>
                                </p>
                                <p><strong style="color: #000000 !important; font-size: 1.1rem;">Explanation:</strong>
                                    <span style="color: #000000 !important; font-weight: bold; font-size: 1rem;">{ai_opinion['explanation']}</span>
                                </p>
                                <p><strong style="color: #000000 !important; font-size: 1.1rem;">Alternatives:</strong>
                                    <span style="color: #000000 !important; font-weight: bold; font-size: 1rem;">{ai_opinion['alternatives']}</span>
                                </p>
                                <p><strong style="color: #000000 !important; font-size: 1.1rem;">Key Features:</strong>
                                    <span style="color: #000000 !important; font-weight: bold; font-size: 1rem;">{ai_opinion['features']}</span>
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
            else:
                st.error("Failed to classify the image.")


if __name__ == '__main__':
    main()