# Number Extraction From Scanned Paper

A computer vision and machine learning project that automatically detects and recognizes handwritten digits from scanned paper images using OpenCV and scikit-learn.

## 🎯 Overview

This project implements digit recognition from scanned documents using image processing techniques and machine learning models. It can process scanned images containing handwritten digits, detect individual digits using contour detection, and classify them using K-Nearest Neighbors (KNN), Support Vector Machine (SVM), or Convolutional Neural Network (CNN) models.

## ✨ Features

- **Multiple Model Support**: Choose between KNN, SVM, or CNN models for digit recognition
- **Custom Training**: Train models on your own handwritten digit datasets
- **Automatic Digit Detection**: Uses contour detection and hierarchy analysis to locate digits in images
- **HOG Feature Extraction**: Histogram of Oriented Gradients (HOG) for robust feature representation
- **Excel Export**: Exports recognized digits with their coordinates to Excel format
- **Visual Output**: Generates annotated images showing detected digits with bounding boxes and predictions

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- pip (Python package manager)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/AnirudhDattu/Number-Extraction-From-Scanned-Paper.git
cd Number-Extraction-From-Scanned-Paper
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

**Note:** The `pkg-resources==0.0.0` line in `requirements.txt` may cause issues on some systems. If you encounter errors, comment out or remove this line.

## 📖 Usage

### Basic Usage

The project provides two main scripts:

#### 1. `recg.py` - Traditional ML Approach (KNN/SVM)

This script uses KNN and SVM models with HOG features:

```bash
python recg.py
```

**What it does:**
- Loads custom training data from `custom_train_digits.jpg`
- Trains both KNN and SVM models
- Processes test image (`test3.jpg`)
- Outputs results to the `output/` folder

#### 2. `recog2.py` - Deep Learning Approach (CNN)

This script uses a Convolutional Neural Network:

```bash
python recog2.py
```

**What it does:**
- Trains a CNN model on custom digit data
- Evaluates model performance
- Processes test images with the trained model

### Custom Training Data

To use your own handwritten digits for training:

1. Create a training image similar to `custom_train_digits.jpg`
2. Arrange digits in rows of 10 (0-9)
3. Update the file path in the script:
   ```python
   TRAIN_USER_IMG = 'your_custom_train_digits.jpg'
   ```

### Processing Your Own Images

1. Place your test image in the project directory
2. Update the test image path in the script:
   ```python
   TEST_USER_IMG = 'your_test_image.jpg'
   ```
3. Run the script

## 📁 Project Structure

```
Number-Extraction-From-Scanned-Paper/
│
├── recg.py                      # Main script with KNN/SVM models
├── recog2.py                    # CNN-based recognition script
├── needed.py                    # Utility function for image resizing
├── requirements.txt             # Python dependencies
│
├── digits.png                   # MNIST training data (1000x1000)
├── custom_train_digits.jpg      # Custom handwritten training data
├── test1.jpg                    # Test image 1
├── test2.jpg                    # Test image 2
├── test3.jpg                    # Test image 3
├── test_image.png              # Additional test image
│
├── output/                      # Output directory
│   ├── original_overlay.png     # Input image with bounding boxes
│   ├── final_digits.png         # Clean output with recognized digits
│   └── recognized_digits_data.xlsx  # Excel file with digit data
│
└── training_box_overlay.png    # Training data visualization
```

## 🧠 Models

### 1. K-Nearest Neighbors (KNN)
- Simple and effective for digit recognition
- Default k=3 or k=4
- Fast prediction time

### 2. Support Vector Machine (SVM)
- Uses RBF kernel
- Better accuracy than KNN
- Good generalization

### 3. Convolutional Neural Network (CNN)
- Deep learning approach
- Best accuracy for complex patterns
- Requires TensorFlow/Keras

## 🔧 How It Works

1. **Image Preprocessing**:
   - Convert to grayscale
   - Apply thresholding
   - Morphological operations (erosion/dilation)

2. **Digit Detection**:
   - Find contours in the processed image
   - Filter contours based on size and hierarchy
   - Extract bounding rectangles

3. **Feature Extraction**:
   - Resize detected digits to 28x28 pixels
   - Extract HOG features (10 orientations, 5x5 pixels per cell)

4. **Classification**:
   - Feed HOG features to trained model
   - Predict digit class (0-9)

5. **Output Generation**:
   - Draw bounding boxes and predictions on original image
   - Export coordinates and digits to Excel
   - Save annotated images

## 📊 Output Files

After processing, the following files are generated in the `output/` folder:

- **original_overlay.png**: Original image with green bounding boxes and blue digit labels
- **final_digits.png**: Clean white background with only the recognized digits
- **recognized_digits_data.xlsx**: Excel spreadsheet containing:
  - X coordinate of each digit
  - Y coordinate of each digit
  - Recognized digit value

## 🎓 Training Data Format

The custom training image should:
- Contain digits arranged in rows
- Have 10 digits per row (0-9)
- Use clear, separated handwriting
- Have good contrast between digits and background

## 🔍 Key Parameters

You can adjust these parameters in the scripts:

- **DIGIT_WIDTH**: 10 (width of training digits)
- **DIGIT_HEIGHT**: 20 (height of training digits)
- **IMG_WIDTH**: 28 (resized width for processing)
- **IMG_HEIGHT**: 28 (resized height for processing)
- **Contour filters**: Adjust size thresholds in `get_digits()` function

## 📦 Dependencies

Main libraries used:
- **OpenCV (cv2)**: Image processing and computer vision
- **scikit-learn**: Machine learning models (KNN, SVM)
- **scikit-image**: HOG feature extraction
- **NumPy**: Numerical operations
- **Pandas**: Data handling and Excel export
- **Matplotlib**: Visualization
- **TensorFlow/Keras**: Deep learning (for CNN model)
- **Pillow**: Image manipulation

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests
- Improve documentation

## 📝 Notes

- The project works best with clear, well-separated handwritten digits
- Adjust morphological operation parameters for different image qualities
- CNN model requires more computational resources but provides better accuracy
- Training data quality significantly impacts recognition accuracy

## 🐛 Troubleshooting

**Issue**: Low recognition accuracy
- **Solution**: Use custom training data that matches your handwriting style

**Issue**: Digits not detected
- **Solution**: Adjust contour size thresholds in `get_digits()` function

**Issue**: Import errors
- **Solution**: Ensure all dependencies are installed correctly

**Issue**: `pkg-resources` error
- **Solution**: Remove or comment out the `pkg-resources==0.0.0` line from `requirements.txt`

## 📄 License

This project is open source and available for educational and research purposes.

## 👨‍💻 Author

Anirudh Dattu

## 🌟 Acknowledgments

- MNIST dataset for initial training data
- OpenCV community for excellent documentation
- scikit-learn for machine learning tools
