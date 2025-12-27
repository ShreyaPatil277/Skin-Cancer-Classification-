import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("skin_cancer_model.h5")

img_path = "sample.jpg"  # put image in project folder
img = image.load_img(img_path, target_size=(224,224))
img = image.img_to_array(img) / 255.0
img = np.expand_dims(img, axis=0)

pred = model.predict(img)

if pred[0][0] > 0.5:
    print("⚠️ Malignant (High Risk)")
else:
    print("✅ Benign (Low Risk)")
