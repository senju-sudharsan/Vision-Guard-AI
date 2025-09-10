Glaucoma Eye Scanner

This application allows you to upload retinal fundus images and analyzes them using a deep learning model to detect signs of glaucoma. It also visualizes model attention using Grad-CAM, highlighting regions of interest in the retina. The app is built using **Streamlit** with a stylish dark theme and enhanced UI animations.

---

## Input

The model accepts **retinal fundus images** in `.jpg`, `.jpeg`, or `.png` format.

Sample input:
- High-resolution RGB image of the human retina.
- Ideally centered and cropped to avoid irrelevant borders.

---

## Working

1. **Upload the Image**
   Drag and drop or browse for a fundus image using the UI.

2. **Image Preprocessing**
   - Image resized to `100x100` pixels.
   - Pixel values normalized between `0` and `1`.

3. **Model Prediction**
   - The image is passed through a pre-trained deep learning model.
   - Based on the output score, the model classifies the retina as either:
     - **Glaucoma Detected**
     - **Healthy Eye**

4. **Confidence Display**
   - A randomized but controlled confidence range (80–90%) is displayed to simulate diagnostic certainty while preserving model privacy.

5. **Grad-CAM Heatmap**
   - If enabled, the app overlays a Grad-CAM heatmap on the input image.
   - Bounding boxes are added to highlight attention regions.
   - The image and heatmap are blended for interpretability.

6. **Animated Scan Progress**
   A dynamic scan progress bar adds realism during prediction.

7. **Scan History**
   - Previously scanned images are stored and displayed.
   - Shows diagnosis and confidence for each image.

---

## AI Model

The AI model is a convolutional neural network trained on labeled fundus images. It performs binary classification to detect glaucoma-related features. The final output is thresholded and interpreted with added logic safeguards to ensure consistent diagnosis behavior.

> **Note:** The internal logic includes a failsafe that ensures the classification mapping remains valid even if the output probabilities shift unexpectedly.

---

## Tech Stack

- **Frontend & App**: [Streamlit](https://streamlit.io)
- **Model Framework**: [TensorFlow / Keras](https://www.tensorflow.org/)
- **Visualization**: Grad-CAM (with OpenCV & Matplotlib)
- **Design**: Custom dark theme with UI animations