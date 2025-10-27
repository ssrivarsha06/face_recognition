import cv2
import face_recognition
import pickle

name = input("enter name: ")
ref_id = input("enter id: ")

# Load or create the reference name dictionary
try:
    f = open("embeddings/ref_name.pkl", "rb")
    ref_dictt = pickle.load(f)
    f.close()
except:
    ref_dictt = {}

ref_dictt[ref_id] = name
f = open("embeddings/ref_name.pkl", "wb")
pickle.dump(ref_dictt, f)
f.close()

# Load or create the embedding dictionary
try:
    f = open("embeddings/ref_embed.pkl", "rb")
    embed_dictt = pickle.load(f)
    f.close()
except:
    embed_dictt = {}

webcam = cv2.VideoCapture(0)

for i in range(5):
    while True:
        check, frame = webcam.read()
        cv2.imshow("Capturing", frame)
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = small_frame[:, :, ::-1]

        key = cv2.waitKey(1)
        if key == ord('s'):
            face_locations = face_recognition.face_locations(rgb_small_frame)
            if face_locations != []:
                face_encoding = face_recognition.face_encodings(frame)[0]
                if ref_id in embed_dictt:
                    embed_dictt[ref_id] += [face_encoding]
                else:
                    embed_dictt[ref_id] = [face_encoding]
                print(f"Captured image {i+1}/5")
                break  # move on to next capture
        elif key == ord('q'):
            print("Turning off camera.")
            webcam.release()
            print("Camera off.")
            print("Program ended.")
            cv2.destroyAllWindows()
            exit()

webcam.release()
cv2.waitKey(1)
cv2.destroyAllWindows()

# Save the embeddings dictionary
f = open("embeddings/ref_embed.pkl", "wb")
pickle.dump(embed_dictt, f)
f.close()

print("Embeddings have been saved successfully.")
