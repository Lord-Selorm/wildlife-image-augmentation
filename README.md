# Wildlife Image Augmentation

Image processing pipeline for augmenting COCO animal dataset to train wildlife detection models for documentary footage analysis.

## Project Overview

This project creates a data augmentation pipeline for wildlife documentary footage analysis. The pipeline processes COCO animal images through various transformations to create diverse training datasets for object detection models, helping automate the examination of countless hours of footage filmed by hidden cameras.

## Features

- **Image Resizing**: Configurable image dimensions
- **Rotation**: Adjustable rotation angles
- **Histogram Equalization**: Adaptive histogram equalization with configurable clip limits
- **Batch Processing**: Processes multiple images in a pipeline

## Dataset

Uses 5 animal images from the COCO (Common Objects in Context) dataset:
- 000000546829.jpg
- 000000012062.jpg  
- 000000417085.jpg
- 000000269314.jpg
- 000000575357.jpg

## Dependencies

- matplotlib
- scikit-image

## Usage

```python
import matplotlib.pyplot as plt
from skimage.transform import resize, rotate 
from skimage.exposure import equalize_adapthist

# Load and process images
file_names = ["000000546829.jpg","000000012062.jpg","000000417085.jpg","000000269314.jpg","000000575357.jpg"]

# Apply transformations
transformed_images = image_processing(
    file_names, 
    size=(500, 500), 
    rotation_angle=90, 
    equalization_clip_limit=1
)

# Display result
plt.imshow(transformed_images[0])
plt.show()
```

## Pipeline Function

```python
def image_processing(file_names, size=(250, 250), rotation_angle=0, equalization_clip_limit=None):
    """
    Process images through resizing, rotation, and histogram equalization.
    
    Parameters:
    - file_names: List of image file paths
    - size: Target dimensions (width, height)
    - rotation_angle: Rotation angle in degrees
    - equalization_clip_limit: Clip limit for adaptive histogram equalization
    
    Returns:
    - List of processed images
    """
```

## Applications

- Wildlife documentary footage analysis
- Object detection model training
- Data augmentation for computer vision
- Automated wildlife monitoring systems

## License

This project is open source and available under the [MIT License](LICENSE).

## Topics

image-processing, data-augmentation, computer-vision, wildlife-detection, coco-dataset, scikit-image
