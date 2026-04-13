import cv2
import mediapipe as mp
import numpy as np
import winsound  # for vibration/beep (Windows)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# Left eye landmarks
LEFT_EYE = [33, 160, 158, 133, 153, 144]

def calculate_EAR(landmarks, eye):
    p1 = np.array([landmarks[eye[0]].x, landmarks[eye[0]].y])
    p2 = np.array([landmarks[eye[1]].x, landmarks[eye[1]].y])
    p3 = np.array([landmarks[eye[2]].x, landmarks[eye[2]].y])
    p4 = np.array([landmarks[eye[3]].x, landmarks[eye[3]].y])
    p5 = np.array([landmarks[eye[4]].x, landmarks[eye[4]].y])
    p6 = np.array([landmarks[eye[5]].x, landmarks[eye[5]].y])

    vertical1 = np.linalg.norm(p2 - p6)
    vertical2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)

    return (vertical1 + vertical2) / (2.0 * horizontal)

cap = cv2.VideoCapture(0)

EAR_THRESHOLD = 0.23
blink_frames = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            ear = calculate_EAR(landmarks, LEFT_EYE)

            # If eyes closed
            if ear < EAR_THRESHOLD:
                blink_frames += 1
            else:
                # If closed for some frames → trigger alert
                if blink_frames > 5:
                    cv2.putText(frame, "DROWSY!", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

                    # 🔊 Beep (simulate vibration)
                    winsound.Beep(1000, 500)

                blink_frames = 0

    cv2.imshow("Blink Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
