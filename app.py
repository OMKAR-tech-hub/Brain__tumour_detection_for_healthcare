from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename
import os
import cv2 as cv
from PIL import Image
from predictTumor import predictTumor
from displayTumor import DisplayTumor

app = Flask(__name__)
app.secret_key = "brain_secret_key"  # Needed for session tracking

UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

DT = DisplayTumor()

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Store last uploaded file name for later use
    session['last_file'] = filename

    image = cv.imread(filepath)
    result = predictTumor(image)

    if result > 0.5:
        label = "Tumor Detected"
        color = "red"
    else:
        label = "No Tumor"
        color = "green"

    return render_template(
        'result.html',
        filename=filename,
        result=label,
        color=color
    )


@app.route('/segment', methods=['POST'])
def segment():
    # Use last uploaded file instead of requiring a new upload
    filename = session.get('last_file', None)
    if not filename:
        return redirect(url_for('index'))  # No file uploaded yet

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        image = Image.open(filepath)
        DT.readImage(image)
        DT.removeNoise()
        DT.displayTumor()

        result_path = os.path.join(app.config['RESULT_FOLDER'], filename)
        cv.imwrite(result_path, DT.getImage())

        return render_template(
            'tumor_view.html',
            original_image=filename,
            processed_image=filename
        )
    except Exception as e:
        print("Error during segmentation:", e)
        return f"Error while processing image: {e}"


if __name__ == "__main__":
    app.run(debug=True)
