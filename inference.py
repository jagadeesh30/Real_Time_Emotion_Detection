import cv2, argparse, tensorflow as tf
from model_utils import EMO_CLASSES

def main(mask_model_path, emotion_model_path):
    mask_model = tf.keras.models.load_model(mask_model_path)
    emo_model = tf.keras.models.load_model(emotion_model_path)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x,y,w,h) in faces:
            face = frame[y:y+h, x:x+w]
            face_mask = cv2.resize(face, (128,128))/255.0
            face_emotion = cv2.resize(face, (64,64))/255.0
            mask_prob = float(mask_model.predict(face_mask[None,...])[0][0])
            emo_pred = emo_model.predict(face_emotion[None,...])[0]
            emo_label = EMO_CLASSES[emo_pred.argmax()]
            color = (0,255,0) if mask_prob>0.5 else (0,0,255)
            cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
            cv2.putText(frame,f"Mask:{mask_prob:.2f} Emo:{emo_label}",(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2)
        cv2.imshow('Mask & Emotion Detection', frame)
        if cv2.waitKey(1)&0xFF==ord('q'): break
    cap.release(); cv2.destroyAllWindows()

if __name__ == '__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--mask-model', required=True)
    a.add_argument('--emotion-model', required=True)
    args=a.parse_args()
    main(args.mask_model, args.emotion_model)
