from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import base64
import pickle
import face_recognition
import os

app = Flask(__name__, static_folder='static')

# Load embeddings and names (on demand)
def reload_data():
    global ref_dictt, embed_dictt
    try:
        with open("embeddings/ref_name.pkl", "rb") as f:
            ref_dictt = pickle.load(f)
    except FileNotFoundError:
        ref_dictt = {}

    try:
        with open("embeddings/ref_embed.pkl", "rb") as f:
            embed_dictt = pickle.load(f)
    except FileNotFoundError:
        embed_dictt = {}

reload_data()

@app.route('/')
def landing_page():
    return app.send_static_file('landing.html')


@app.route('/admin')
def serve_admin():
    return send_from_directory('static', 'admin_register.html')

@app.route('/login')
def serve_login():
    return send_from_directory('static', 'login.html')

@app.route('/dashboard')
def dashboard_page():
    return app.send_static_file('dashboard.html')

@app.route('/admin/register', methods=['POST'])
def admin_register():
    data = request.json
    name = data.get('name')
    ref_id = data.get('id')
    images = data.get('images')

    if not name or not ref_id or not images or len(images) < 5:
        return jsonify({'status':'error', 'message':'Invalid input or at least 5 images required'})

    reload_data()

    ref_dictt[ref_id] = name
    with open("embeddings/ref_name.pkl", "wb") as f:
        pickle.dump(ref_dictt, f)

    encodings = []
    for img_data in images:
        try:
            img_bytes = base64.b64decode(img_data.split(',')[1])
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            rgb_img = img[:, :, ::-1]
            locations = face_recognition.face_locations(rgb_img)
            if not locations:
                continue
            encoding = face_recognition.face_encodings(rgb_img, locations)[0]
            encodings.append(encoding)
        except Exception:
            continue

    if not encodings:
        return jsonify({'status':'error', 'message':'No valid faces found in images'})

    if ref_id in embed_dictt:
        embed_dictt[ref_id].extend(encodings)
    else:
        embed_dictt[ref_id] = encodings

    with open("embeddings/ref_embed.pkl", "wb") as f:
        pickle.dump(embed_dictt, f)

    return jsonify({'status':'success', 'message':'User registered successfully'})

@app.route('/recognize', methods=['POST'])
def recognize():
    data = request.json
    img_data = data.get('image')

    if not img_data:
        return jsonify({'status':'error', 'message':'No image provided'})

    reload_data()

    try:
        img_bytes = base64.b64decode(img_data.split(',')[1])
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception:
        return jsonify({'status': 'error', 'message': 'Invalid image data'})

    rgb_img = img[:, :, ::-1]
    face_locations = face_recognition.face_locations(rgb_img)
    face_encodings = face_recognition.face_encodings(rgb_img, face_locations)

    if not face_encodings:
        return jsonify({'status': 'error', 'message': 'No face detected'})

    face_encoding = face_encodings[0]

    known_face_encodings = []
    known_face_ids = []
    for ref_id, embed_list in embed_dictt.items():
        for embed in embed_list:
            known_face_encodings.append(embed)
            known_face_ids.append(ref_id)

    if len(known_face_encodings) == 0:
        return jsonify({'status': 'error', 'message': 'No registered users'})

    matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
    best_index = np.argmin(face_distances)

    if matches[best_index]:
        user_id = known_face_ids[best_index]
        user_name = ref_dictt.get(user_id, "Unknown")
        return jsonify({'status': 'success', 'user_id': user_id, 'user_name': user_name})
    else:
        return jsonify({'status': 'unauthorized', 'message': 'Unidentified user'})

if __name__ == '__main__':
    os.makedirs("embeddings", exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)
