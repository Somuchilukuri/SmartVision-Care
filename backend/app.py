from flask import Flask, render_template, request, jsonify
import base64
import cv2
import numpy as np
from fall_detection.fall_detect import detect_falls

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json()
    frame_data = data['frame'].split(",")[1]
    decoded = base64.b64decode(frame_data)

    np_arr = np.frombuffer(decoded, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    fall = detect_falls(frame)
    return jsonify({"fall": fall})

if __name__ == "__main__":
    app.run(debug=True)
