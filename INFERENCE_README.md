# Pothole Detection Inference Script

This script allows you to run YOLOv11 pothole detection inference locally on images, videos, or directories.

## Requirements

Install the required package:

```bash
pip install ultralytics
```

## Quick Start

### 1. Basic Usage

Navigate to the inference folder and run:

```bash
cd inference

# Run inference on an image
python inference.py --source path/to/image.jpg --weights path/to/best.pt

# Run inference on a video
python inference.py --source path/to/video.mp4 --weights path/to/best.pt

# Run inference on all images in a folder
python inference.py --source path/to/folder/ --weights path/to/best.pt
```

All outputs will be saved to `./inference_output/` by default.

### 2. Custom Configuration

```bash
# Adjust confidence threshold (0.0-1.0)
python inference.py --source ../video.mp4 --weights ../best.pt --conf 0.5

# Change output directory
python inference.py --source ../video.mp4 --weights ../best.pt --output ./my_results

# Specify device (auto-detect by default)
python inference.py --source ../image.jpg --weights ../best.pt --device 0  # GPU 0
python inference.py --source ../image.jpg --weights ../best.pt --device cpu  # Force CPU
```

### 3. Save Detection Labels

```bash
# Save bounding box coordinates and labels as text files
python inference.py --source ../video.mp4 --weights ../best.pt --save-txt

# Include confidence scores in text output
python inference.py --source ../video.mp4 --weights ../best.pt --save-txt --save-conf
```

### 4. Display Results in Real-time

```bash
# Show detection results while processing (images only)
python inference.py --source ../image.jpg --weights ../best.pt --show
```

## Command-line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--source` | str | Required | Path to input image, video, or directory |
| `--weights` | str | Required | Path to trained model weights (e.g., best.pt) |
| `--conf` | float | 0.25 | Confidence threshold (0.0-1.0) |
| `--iou` | float | 0.6 | IoU threshold for Non-Maximum Suppression |
| `--imgsz` | int | 640 | Input image size |
| `--device` | str | auto | Device to run on (auto, 0, cpu) |
| `--output` | str | ./inference_output | Output directory |
| `--save-txt` | flag | False | Save results in YOLO text format |
| `--save-conf` | flag | False | Save confidence scores in text output |
| `--show` | flag | False | Display results in real-time (images only) |
| `--no-save` | flag | False | Do not save annotated images/videos |

## Examples

### Example 1: Basic Image Inference

```bash
cd inference
python inference.py \
    --source ../test_images/road.jpg \
    --weights ../runs/detect/train/weights/best.pt
```

**Output:** Annotated image saved to `./inference_output/road.jpg`

### Example 2: Video Inference with Custom Settings

```bash
cd inference
python inference.py \
    --source ../videos/road_footage.mp4 \
    --weights ../runs/detect/train/weights/best.pt \
    --conf 0.4 \
    --output ./my_video_results
```

**Output:** Annotated video saved to `./my_video_results/road_footage.avi`

### Example 3: Batch Processing with Label Export

```bash
cd inference
python inference.py \
    --source ../test_images/ \
    --weights ../runs/detect/train/weights/best.pt \
    --save-txt \
    --save-conf \
    --conf 0.3
```

**Output:**
- Annotated images in `./inference_output/`
- Text files with detections in `./inference_output/labels/`

### Example 4: CPU Inference (No GPU)

```bash
cd inference
python inference.py \
    --source ../test_images/road.jpg \
    --weights ../runs/detect/train/weights/best.pt \
    --device cpu
```

## Output Format

### Annotated Images/Videos
- Bounding boxes drawn around detected potholes
- Confidence scores displayed on each detection
- Saved in the output directory

### Text Files (with --save-txt)
Each detection saved as one line in YOLO format:
```
<class_id> <x_center> <y_center> <width> <height> <confidence>
```

Example:
```
0 0.521 0.347 0.123 0.089 0.87
```

## Supported Input Formats

### Images
- `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`

### Videos
- `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`

### Other
- Image directories (processes all images)
- Webcam (use `--source 0`)
- RTSP/HTTP streams

## Troubleshooting

### Issue: "Model weights not found"
**Solution:** Ensure the path to your trained model is correct. If you trained using the notebook, the weights should be at:
```
./runs/detect/train/weights/best.pt
```

### Issue: "CUDA out of memory"
**Solution:** Use CPU instead:
```bash
python inference.py --source video.mp4 --weights best.pt --device cpu
```

### Issue: Ultralytics not installed
**Solution:** Install the package:
```bash
pip install ultralytics
```

### Issue: Video output not playing
**Solution:** Convert the output video using ffmpeg:
```bash
ffmpeg -i runs/detect/predict/video.avi -vcodec libx264 -crf 23 output.mp4
```

## Tips

1. **Adjust confidence threshold:** Lower values detect more potholes but may include false positives. Higher values are more conservative.

2. **GPU vs CPU:** GPU is significantly faster for video processing. CPU works fine for single images.

3. **Batch processing:** Point `--source` to a folder to process multiple images at once.

4. **Video compression:** The output AVI files can be large. Use ffmpeg to compress them to MP4.

## Using Trained Weights from Google Drive

If your trained model is on Google Drive (from the Colab notebook):

1. Download `best.pt` from Drive path:
   ```
   /content/drive/MyDrive/potholes-detection/runs/detect/train/weights/best.pt
   ```

2. Save it locally and use in the script:
   ```bash
   python inference.py --source video.mp4 --weights ./best.pt
   ```

## Help

For full help message:
```bash
python inference.py --help
```
