# Plant Disease Detector

A web app that identifies plant diseases from a photo of a leaf. Upload a picture of a pepper bell, potato or tomato leaf, and a deep learning model tells you which of 15 conditions it has (or whether it's healthy) and suggests a next step.

Group project for the Diploma in AI & Data Engineering (Nanyang Polytechnic), by **Keagan, Ng Xin, Ryan and Edric**.

---

## Why we built it

Plant diseases still destroy crops around the world and contribute to famine in less fortunate countries. Catching a disease early lets farmers isolate affected plants or take preventive measures before it spreads, which prevents heavy losses.

**Potential users:** modern urban farmers, farmers in less privileged countries, and big multinational companies.

## Features

- **Image preview**: check you picked the right photo before analysing
- **Loading feedback** while the model is working
- **Colour-coded results**
- **Next-step suggestions** after each prediction
- **"Try Another Image"** button to start again
- Minimal, intuitive single-page layout

## How it works

```mermaid
flowchart LR
    A[Leaf photo<br/>uploaded] --> B[HSV leaf<br/>segmentation]
    B --> C[Resize to 128×128<br/>scale to 0–1]
    C --> D[CNN model<br/>best_cnn_model.keras]
    D --> E[Disease name<br/>shown on page]
```

1. The user uploads a leaf image on the web page.
2. Flask (`app.py`) segments the leaf in **HSV colour space**: it keeps green hues (`[25, 40, 40]` to `[85, 255, 255]`), cleans the mask with dilation and erosion, crops the largest contour and pads it to a square, which removes most of the background.
3. The leaf is resized to **128×128** and the pixel values are scaled to 0–1.
4. The trained model (`best_cnn_model.keras`) predicts one of 15 classes.
5. Flask sends the result back as JSON and the page displays it with a suggested next step.

## Dataset

[PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) from Kaggle: 20,639 leaf images of different diseases in **15 classes** across 3 plants.

| Plant | Classes |
|---|---|
| Pepper bell | Bacterial spot, Healthy |
| Potato | Early blight, Late blight, Healthy |
| Tomato | Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites (two-spotted), Target spot, Mosaic virus, Yellow leaf curl virus, Healthy |

## Model and training

### Data and preprocessing
- **HSV-based leaf segmentation:** leaves are segmented in HSV colour space to remove backgrounds, thresholding green hues (`[25, 40, 40]` → `[85, 255, 255]`) and cropping the largest contour
- **Resizing and normalisation:** segmented leaves are resized to 128×128 and pixel values scaled to [0, 1] by dividing by 255 (our slides said 256×256, but the final training run used 128×128)
- **Data split:** 80% training (16,511 images), 20% validation (4,128 images), with an optional separate test set for final checks

### CNN architecture
- **Convolution blocks** with filters 32 → 64 → 128 → 256, each block being Conv → BatchNorm → MaxPool
- **Dropout** to randomly "turn off" neurons and reduce overfitting
- **Dense layer** of ~512 units, followed by BatchNorm and Dropout
- **Output:** final Dense layer (15 units, softmax) for the 15 disease categories
- 5,119,183 total parameters

### Training methodology
- **Data augmentation:** rotations, shifts, zooms and flips (Keras `ImageDataGenerator`)
- **ModelCheckpoint** saves the model with the best validation accuracy
- **Optimizer:** Adam (learning rate = 1e-4)
- **ReduceLROnPlateau** lowers the learning rate if validation accuracy stalls
- **EarlyStopping** halts training when there's no further improvement
- Up to 50 epochs, batch size 32. EarlyStopping ended training at epoch 44 and restored the best weights from epoch 34

### Results

| Metric | Value |
|---|---|
| Training accuracy | ~97% (0.9703) |
| Validation accuracy | ~91% (0.9135) |
| Validation loss | 0.2839 |

This indicates strong generalisation on unseen data.

![Accuracy and loss curves](docs/accuracy_loss.png)

<details>
<summary>Confusion matrix</summary>

![Confusion matrix](docs/confusion_matrix.png)

</details>

### Key takeaways
- **HSV segmentation** focuses the model on leaf features and improves consistency
- **Data augmentation** reduces overfitting, which is vital for small or imbalanced datasets
- **Custom CNN architecture:** multiple conv blocks + dropout + batch norm give a good balance of accuracy and efficiency
- **Callbacks and EarlyStopping** save training time and prevent overfitting

The training notebook, with all its outputs, is in [`notebook/plant4.ipynb`](notebook/plant4.ipynb).

## How we linked the model
- **Model loading:** the trained CNN model (`best_cnn_model.keras`) is loaded into Flask at startup
- **Image upload and processing:** users upload a leaf image through the web page, and Flask processes it with HSV segmentation, resizing and normalisation
- **Model prediction:** the processed image is passed to the CNN model, which predicts the disease
- **Returning the result:** Flask maps the prediction to the correct disease name and sends it back as JSON, and the web app shows the result and a suggested next step
- **Seamless integration:** Flask acts as the bridge between the frontend and the AI model, enabling real-time plant disease detection

## Running it locally

Full step-by-step instructions with screenshots are in the [User Manual](docs/User_Manual.pdf).

**You need:** Python 3.10–3.12, an internet connection to install the libraries, and the trained model file `best_cnn_model.keras`.

> **The trained model is not included in this repository.** It's the `best_cnn_model.keras` file saved by `notebook/plant4.ipynb`. (The user manual in `docs/` mentions an older `best_cnn_model.h5`; the app now uses the `.keras` file.) Place `best_cnn_model.keras` in the same folder as `app.py` before running the app.

```bash
git clone https://github.com/ryanyongg/plant-disease-detector.git
cd plant-disease-detector
# copy best_cnn_model.keras into this folder
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser, choose a leaf image (JPEG or PNG) and click **Analyze**.

> The model was saved with Keras 2. Newer TensorFlow versions use Keras 3, so `requirements.txt` installs `tf_keras` and `app.py` switches to it automatically.

### Common issues

| Problem | Fix |
|---|---|
| `No module named 'flask'` (or tensorflow, cv2) | Run `pip install -r requirements.txt` again |
| Model file not found | Make sure `best_cnn_model.keras` is in the same folder as `app.py` |
| `Address already in use` | Use another port: `PORT=5001 python app.py` (Windows: `set PORT=5001` then `python app.py`) |
| Wrong or unexpected prediction | Use a clear photo of a single leaf on a plain background |

## Project structure

```
app.py                  Flask server: segmentation, preprocessing, prediction
templates/index.html    Web page
static/style.css        Styling
static/images/          Images used on the page
notebook/plant4.ipynb   Model training notebook
docs/                   User manual and result charts
requirements.txt        Python libraries
```

## Team

| Member | Contributions |
|---|---|
| **Keagan** | Training the models, linking the model to the website, slides, picking images, debugging |
| **Ng Xin** | Creating the Flask app, linking the model to the website, image preprocessing, user manual, picking images, debugging |
| **Ryan** | Creating the website, linking the model to the website, training the model, user manual, slides, picking images, debugging |
| **Edric** | Slides, flow chart, debugging, editing and reformatting |

## Future improvements

- **Mobile app** so people without a computer can use it
- **More crops and diseases** to help farmers who grow other plants
- **Search history** so users can see their past results
- **Real-time video** from drones flying over large farms
- **Better background removal and masking** for more accurate results

## Tech stack

Python · TensorFlow / Keras · CNN · OpenCV · NumPy · Flask · HTML / CSS / JavaScript
