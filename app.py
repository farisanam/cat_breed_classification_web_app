# File: app_with_detector.py
# 🔹 Pastikan meng-install: pip install tensorflow tensorflow-hub pillow opencv-python-headless flask

from flask import Flask, request, render_template
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing import image as keras_image
import os
import traceback

# ====== Konfigurasi deteksi ======
COCO_CAT_CLASS_ID = 17            # ID COCO untuk 'cat'
DETECT_SCORE_THRESHOLD = 0.35     # ambang score deteksi (tuning)
MIN_BOX_AREA_REL = 0.02           # minimal area bbox relatif terhadap gambar (2%)

# ====== Load model detektor (TensorFlow Hub) - dilakukan sekali ======
# Catatan: model hub besar; butuh internet saat pertama kali load.
try:
    DETECTOR = hub.load("https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")
    print("Detektor TF-Hub berhasil dimuat.")
except Exception as e:
    print("Gagal memuat TF-Hub detector:", e)
    DETECTOR = None

# ====== Load model binary/probabilistik fallback (opsional) ======
# kalau ingin fallback ke model biner yang sudah dilatih (jika DETECTOR None)
FALLBACK_BINARY = None
try:
    if os.path.exists("cat_notcat_model.h5"):
        FALLBACK_BINARY = tf.keras.models.load_model("cat_notcat_model.h5")
        print("Loaded fallback cat/not-cat binary model.")
except Exception as e:
    print("No fallback binary model available:", e)

# ====== Load Breed Classifier (VGG16 hasil training kamu) ======
BREED_CLASSIFIER = None
breed_labels = ['Domestik', 'Himalaya', 'Persia']  # sesuaikan urutan label Anda
try:
    # final_model.keras atau .h5 tergantung format simpananmu
    if os.path.exists("final_model.keras"):
        BREED_CLASSIFIER = tf.keras.models.load_model("final_model.keras")
    elif os.path.exists("final_model.h5"):
        BREED_CLASSIFIER = tf.keras.models.load_model("final_model.h5")
    else:
        print("Model breed classifier tidak ditemukan (final_model.keras / .h5).")
    print("Loaded breed classifier.")
except Exception as e:
    print("Gagal memuat breed classifier:", e)
    BREED_CLASSIFIER = None

# ====== Utility: baca gambar dan kembalikan PIL + numpy ======
def load_image_pil(img_path):
    img = Image.open(img_path).convert("RGB")
    return img

# ====== Fungsi deteksi kucing dengan TF-Hub detector ======
def is_cat_in_image_tfhub(img_path, score_thresh=DETECT_SCORE_THRESHOLD, min_box_area_rel=MIN_BOX_AREA_REL):
    if DETECTOR is None:
        return None  # menandakan detector tidak tersedia

    # Baca image (PIL) dan buat tensor uint8 [1, H, W, 3]
    pil_img = load_image_pil(img_path)
    img_w, img_h = pil_img.size
    img_np = np.array(pil_img)  # uint8
    input_tensor = tf.convert_to_tensor(img_np, dtype=tf.uint8)
    input_tensor = tf.expand_dims(input_tensor, 0)

    # Jalankan detektor
    try:
        result = DETECTOR(input_tensor)
        # result biasanya dict tensor: detection_scores, detection_classes, detection_boxes, num_detections
        result = {k: v.numpy() for k, v in result.items()}
        scores = result.get("detection_scores", result.get("detection_score", None))
        classes = result.get("detection_classes", None)
        boxes = result.get("detection_boxes", None)

        if scores is None or classes is None or boxes is None:
            return False

        scores = np.array(scores)[0]
        classes = np.array(classes)[0].astype(np.int32)
        boxes = np.array(boxes)[0]  # normalized y1,x1,y2,x2

        for i, s in enumerate(scores):
            if s < score_thresh:
                continue
            cls = classes[i]
            if cls == COCO_CAT_CLASS_ID:
                y1, x1, y2, x2 = boxes[i]
                box_area_rel = max(0.0, (y2 - y1) * (x2 - x1))
                # pastikan ukuran bbox tidak terlalu kecil
                if box_area_rel >= min_box_area_rel:
                    return True
        return False
    except Exception:
        traceback.print_exc()
        return False

# ====== Fallback: deteksi dengan model biner probabilistik (jika DETECTOR tidak ada) ======
def is_cat_in_image_fallback(img_path, prob_threshold=0.5):
    if FALLBACK_BINARY is None:
        return None
    img = keras_image.load_img(img_path, target_size=(224,224))
    x = keras_image.img_to_array(img) / 255.0
    x = np.expand_dims(x, 0)
    try:
        p = float(FALLBACK_BINARY.predict(x)[0][0])
        return p >= prob_threshold
    except Exception:
        return None

# ====== Wrapper: coba TF-Hub, jika tidak tersedia gunakan fallback, jika kedua2 tidak tersedia gunakan probabilistic threshold method ======
def is_cat_in_image(img_path):
    # Primary: tf-hub detector
    if DETECTOR is not None:
        res = is_cat_in_image_tfhub(img_path)
        if res is not None:
            return res
    # Secondary: fallback binary model
    if FALLBACK_BINARY is not None:
        res2 = is_cat_in_image_fallback(img_path)
        if res2 is not None:
            return res2
    # Last resort: probabilistic using breed classifier softmax (jika tersedia) — DETECT if top1 prob low -> not cat
    if BREED_CLASSIFIER is not None:
        try:
            img = keras_image.load_img(img_path, target_size=(224,224))
            x = keras_image.img_to_array(img) / 255.0
            x = np.expand_dims(x, 0)
            probs = BREED_CLASSIFIER.predict(x)[0]
            top1 = float(np.max(probs))
            # jika top1 sangat rendah (misal < 0.4) => kemungkinan bukan kucing
            return top1 >= 0.40
        except Exception:
            return False
    # jika tidak ada model apapun, bilang tidak yakin => treat as not cat
    return False

# ====== Fungsi prediksi breed (saat terdeteksi kucing) ======
def predict_breed(img_path):
    if BREED_CLASSIFIER is None:
        return ("Model breed classifier belum tersedia", 0.0)
    img = keras_image.load_img(img_path, target_size=(224,224))
    x = keras_image.img_to_array(img) / 255.0
    x = np.expand_dims(x, 0)
    probs = BREED_CLASSIFIER.predict(x)[0]
    idx = int(np.argmax(probs))
    label = breed_labels[idx] if idx < len(breed_labels) else str(idx)
    confidence = float(probs[idx])
    return (label, round(confidence * 100, 2))

# ====== Flask app ======
from flask import Flask, request, render_template, send_from_directory
app = Flask(__name__, template_folder='templates')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    img_url = None
    if request.method == 'POST':
        if 'file' not in request.files:
            prediction = "Tidak ada file diunggah"
            return render_template('index.html', prediction=prediction)
        f = request.files['file']
        if f.filename == '':
            prediction = "Tidak ada file dipilih"
            return render_template('index.html', prediction=prediction)

        os.makedirs('uploads', exist_ok=True)
        save_path = os.path.join('uploads', f.filename)
        f.save(save_path)
        img_url = save_path  # local path for preview (template can show /uploads/<name> if serving)

        # Tahap deteksi: apakah ada kucing di gambar (berdasarkan image detection, bukan sekadar prob)
        has_cat = is_cat_in_image(save_path)
        if not has_cat:
            prediction = "Bukan Kucing"
            confidence = None
            return render_template('index.html', prediction=prediction, confidence=confidence, img_path=save_path)

        # Jika ada kucing -> lakukan prediksi ras
        label, conf = predict_breed(save_path)
        prediction = label
        confidence = conf
        return render_template('index.html', prediction=prediction, confidence=confidence, img_path=save_path)

    return render_template('index.html', prediction=prediction)

# Optional: serve uploaded images for preview
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory('uploads', filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
