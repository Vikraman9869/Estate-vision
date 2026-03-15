# Room Classification with Deep Learning

A complete PyTorch project for classifying indoor room images using transfer learning with ResNet50.

## Project Structure

```
PS-1/
├── train_model.py              # Training script with ResNet50 transfer learning
├── predict.py                  # Command-line prediction tool
├── app.py                      # Streamlit web interface
├── requirements.txt            # Python dependencies
├── room_classifier_resnet50.pth # Trained model (generated after training)
├── class_names.txt            # Class names file (generated after training)
└── Datasets/                   # Dataset directory
    ├── train/
    │   ├── bathroom/
    │   ├── bedroom/
    │   ├── corridor/
    │   ├── dining_room/
    │   ├── kitchen/
    │   └── livingroom/
    └── test/
        ├── bathroom/
        ├── bedroom/
        ├── corridor/
        ├── dining_room/
        ├── kitchen/
        └── livingroom/
```

## Features

- **Transfer Learning**: Uses pretrained ResNet50 with frozen convolutional layers
- **Data Augmentation**: Horizontal flip and normalization
- **Training**: 5 epochs with Adam optimizer and CrossEntropyLoss
- **Inference**: Command-line prediction tool
- **Web Interface**: Interactive Streamlit app with image upload
- **Confidence Scores**: Shows prediction confidence for all classes

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Prepare your dataset:
   - Place training images in `Datasets/train/[class_name]/`
   - Place test images in `Datasets/test/[class_name]/`
   - Supported classes: bathroom, bedroom, corridor, dining_room, kitchen, livingroom

## Usage

### Training

Train the model on your dataset:
```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Train ResNet50 with transfer learning
- Save the trained model as `room_classifier_resnet50.pth`
- Save class names as `class_names.txt`

### Command-line Prediction

Predict room type for a single image:
```bash
python predict.py --image path/to/your/image.jpg
```

### Web Interface

Launch the Streamlit web app:
```bash
streamlit run app.py
```

Features:
- Upload images through the web interface
- View predictions with confidence scores
- See probability distribution across all classes
- Responsive design with modern UI

## Model Architecture

- **Base Model**: ResNet50 pretrained on ImageNet
- **Modified**: Final fully connected layer replaced for 6-class classification
- **Input Size**: 224x224 RGB images
- **Training**: Only the final layer is trained (transfer learning)

## Classes

The model classifies images into 6 room categories:
1. 🛁 Bathroom
2. 🛏️ Bedroom
3. 🚪 Corridor
4. 🍽️ Dining Room
5. 👨‍🍳 Kitchen
6. 🛋️ Living Room

## Performance

- **Training Loss**: CrossEntropyLoss
- **Optimizer**: Adam (learning rate: 0.001)
- **Epochs**: 5
- **Batch Size**: 32
- **Data Augmentation**: Random horizontal flip

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Streamlit 1.28+
- PIL (Pillow)
- NumPy
- tqdm

## Notes

- The model automatically uses GPU if available (CUDA)
- Images are normalized using ImageNet statistics
- The web app includes error handling for missing model files
- Sample images from the dataset are displayed in the web interface
