# Pothole Detection using YOLOv11

An automated pothole detection system using YOLOv11 object detection model, identifies potholes in road images and videos.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
  - [Running on Google Colab](#running-on-google-colab)
  - [Running Locally](#running-locally)
- [Project Structure](#project-structure)
- [Model Training](#model-training)
- [Results](#results)
- [License](#license)

## Overview

This project implements a complete pothole detection pipeline:

1. **Data Preparation**: Uses a curated dataset of road images with pothole annotations
2. **Model Training**: Fine-tunes YOLOv11 (nano variant) on pothole data
3. **Validation**: Evaluates model performance using standard metrics (mAP, precision, recall)
4. **Inference**: Detects potholes in images and videos
5. **Visualization**: Displays results with bounding boxes and confidence scores

## Dataset

### Dataset Information

- **Total Images**: 665 annotated road images
- **Annotation Format**: YOLOv8 format
- **Split**: 70% train / 20% validation / 10% test
- **Classes**: 1 class (pothole)
- **Source**: [Atikur Rahman Chitholian's Pothole Dataset](https://github.com/chitholian/Potholes-Detection)
- **License**: ODbL v1.0

### Pre-processing Applied

- Auto-orientation of pixel data with EXIF-orientation stripping
- No additional augmentation techniques were applied

### Dataset Structure

```
pothole_dataset/
├── data.yaml           # Dataset configuration
├── train/              # Training images and labels
│   ├── images/
│   └── labels/
├── valid/              # Validation images and labels
│   ├── images/
│   └── labels/
└── test/               # Test images and labels
    ├── images/
    └── labels/
```


## Requirements

- Python 3.8 or higher
- CUDA-capable GPU (recommended, 8GB+ VRAM)
- For Colab: Google account with Drive access
- For local: See [requirements.txt](requirements.txt)

### Key Dependencies

- `ultralytics` - YOLOv11 implementation
- `torch` - Deep learning framework
- `opencv-python` - Computer vision operations
- `numpy` - Numerical computations
- `matplotlib` - Visualization
- `tqdm` - Progress bars

## Installation

### Google Colab (Recommended)

1. Open the notebook in Google Colab
2. Run the installation cell:
   ```python
   %pip install ultralytics -q
   ```
3. Mount Google Drive when prompted
4. Upload the dataset to your Drive or use the provided paths

### Local Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd potholes-detection
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate 
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download the dataset and place it in the project directory

## Usage

### Running on Google Colab

1. **Open the Notebook**: Upload `potholes-detection-yolov11.ipynb` to Colab
2. **Mount Drive**: Run the Drive mount cell
3. **Install Packages**: Execute the installation cell
4. **Configure Paths**: Ensure paths point to your Drive location
5. **Train Model**: Uncomment and run the training function:
   ```python
   # Auto-detect hardware (recommended)
   results = train_model()

   # Or specify device explicitly
   # results = train_model(device='0')  # Single GPU
   # results = train_model(device='0,1')  # Multi-GPU
   # results = train_model(device='cpu')  # CPU only
   ```
6. **Validate**: Run validation to check model performance
7. **Inference**: Run predictions on test videos/images

### Running Locally

1. **Update Paths**: Modify paths in the configuration cell:
   ```python
   # Comment out Colab paths
   # DATA_YAML_PATH = '/content/drive/MyDrive/...'

   # Use local paths
   DATA_YAML_PATH = './pothole_dataset/data.yaml'
   RESULTS_PATH = './runs/detect/'
   ```

2. **Comment Out Colab-Specific Code**:
   ```python
   # Comment out the Drive mount cell
   # from google.colab import drive
   # drive.mount('/content/drive')
   ```

3. **Run Training**:
   ```bash
   # Option 1: Run in Jupyter Notebook
   jupyter notebook potholes-detection-yolov11.ipynb

   # Option 2: Convert to Python script and run
   jupyter nbconvert --to script potholes-detection-yolov11.ipynb
   python potholes-detection-yolov11.py
   ```

4. **Adjust Batch Size**: If you encounter GPU memory issues, reduce batch size:
   ```python
   BATCH_SIZE = 32  # Or 16, 8 depending on your GPU
   ```

## Project Structure

```
potholes-detection/
├── potholes-detection-yolov11.ipynb  # Main notebook
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── pothole_dataset/                   # Dataset directory
│   ├── data.yaml                      # Dataset configuration
│   ├── train/                         # Training data
│   ├── valid/                         # Validation data
│   ├── test/                          # Test data
│   └── README.roboflow.txt           # Dataset documentation
└── runs/                              # Training outputs (auto-generated)
    └── detect/
        ├── train*/                    # Training run directories
        │   ├── weights/               # Model checkpoints
        │   │   ├── best.pt           # Best model weights
        │   │   └── last.pt           # Last epoch weights
        │   ├── results.png           # Training curves
        │   ├── confusion_matrix.png  # Confusion matrix
        │   └── val_batch*.jpg        # Validation visualizations
        └── predict*/                  # Inference outputs
```

## Model Training

### Unified Training Function

The notebook provides a single, intelligent `train_model()` function that automatically detects and utilizes available hardware. It supports auto-detection, single GPU, multi-GPU (DDP), and CPU training.

#### Basic Usage

```python
# Auto-detect and use available hardware (recommended)
results = train_model()
```

#### Advanced Usage

```python
# Train on specific GPU
results = train_model(device='0', epochs=200, batch_size=32)

# Multi-GPU training
results = train_model(device='0,1', batch_size=64)

# CPU training (automatically adjusts batch size)
results = train_model(device='cpu', epochs=100)

# Custom configuration
results = train_model(
    data_path='./pothole_dataset/data.yaml',
    epochs=150,
    batch_size=64,
    weights='yolo11m.pt',  # Use medium model instead of nano
    device='0',
    run_name='experiment_1'
)
```

### Key Parameters

Parameters you can customize in `train_model()`:

| Parameter     | Default          | Description                                                          |
| ------------- | ---------------- | -------------------------------------------------------------------- |
| `data_path`   | `DATA_YAML_PATH` | Path to dataset configuration file                                   |
| `epochs`      | `150`            | Number of training epochs                                            |
| `batch_size`  | `64`             | Batch size (reduce if GPU memory insufficient)                       |
| `image_size`  | `640`            | Input image dimensions                                               |
| `device`      | `None`           | Device (None=auto, '0'=GPU 0, '0,1'=multi-GPU, 'cpu'=CPU)           |
| `weights`     | `'yolo11n.pt'`   | Pretrained model variant (see below)                                 |
| `run_name`    | `'train'`        | Name for this training run                                           |
| `save_period` | `5`              | Save checkpoint every N epochs                                       |

#### Model Variants

Choose a model variant based on your speed/accuracy requirements:

| Model           | Size        | Speed    | Accuracy | Use Case                 |
| --------------- | ----------- | -------- | -------- | ------------------------ |
| `yolo11n.pt`    | Nano        | Fastest  | Good     | Testing, edge devices    |
| `yolo11s.pt`    | Small       | Fast     | Better   | Balanced performance     |
| `yolo11m.pt`    | Medium      | Moderate | High     | Production               |
| `yolo11l.pt`    | Large       | Slow     | Higher   | High accuracy needed     |
| `yolo11x.pt`    | Extra Large | Slowest  | Highest  | Maximum accuracy         |

### Training Outputs

Training generates the following outputs in `runs/detect/train*/`:

- `weights/best.pt` - Best model based on validation mAP
- `weights/last.pt` - Model from last epoch
- `results.png` - Training curves (loss, mAP, precision, recall)
- `confusion_matrix.png` - Confusion matrix
- `val_batch*_labels.jpg` - Validation images with ground truth
- `val_batch*_pred.jpg` - Validation images with predictions

## Results

### Validation Metrics

The model is evaluated using:

- **mAP50-95**: Mean Average Precision at IoU thresholds 0.5 to 0.95
- **mAP50**: Mean Average Precision at IoU threshold 0.5
- **mAP75**: Mean Average Precision at IoU threshold 0.75
- **Precision**: Ratio of true positives to all positive predictions
- **Recall**: Ratio of true positives to all actual positives

### Inference

Run inference on images or videos:

```python
run_inference(
    source_path='path/to/video.mp4',
    weights_path='runs/detect/train/weights/best.pt',
    confidence_threshold=0.25
)
```

Results are saved to `runs/detect/predict*/` with bounding boxes and confidence scores.

## Troubleshooting

### Common Issues

1. **GPU Out of Memory**:
   - Reduce `BATCH_SIZE` (try 32, 16, or 8)
   - Use a smaller model variant (yolo11n.pt)
   - Reduce `IMAGE_SIZE` (try 416 or 320)

2. **Slow Training on CPU**:
   - Reduce `EPOCHS` to 50-100
   - Use smallest model (yolo11n.pt)
   - Consider using Google Colab for free GPU access

3. **Import Errors**:
   - Ensure all packages are installed: `pip install -r requirements.txt`
   - Restart kernel/runtime after installation

4. **Path Errors**:
   - Verify dataset paths in `data.yaml`
   - For Colab: Ensure Drive is mounted
   - For local: Use relative or absolute paths correctly

## License

This project uses the Pothole Dataset by Atikur Rahman Chitholian, licensed under ODbL v1.0.

## Acknowledgments

- **Dataset**: [Atikur Rahman Chitholian](https://github.com/chitholian/Potholes-Detection)
- **YOLOv11**: [Ultralytics](https://github.com/ultralytics/ultralytics)
- **Roboflow**: For dataset hosting and management

---

For questions or issues, please open an issue on the GitHub repository.
