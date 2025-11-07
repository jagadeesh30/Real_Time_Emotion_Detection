import os, argparse
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model_utils import build_emotion_model

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=12)
    args = p.parse_args()

    train = os.path.join(args.data_dir, 'train')
    val = os.path.join(args.data_dir, 'val')
    datagen = ImageDataGenerator(rescale=1./255, horizontal_flip=True)
    tgen = datagen.flow_from_directory(train, target_size=(64,64), class_mode='sparse')
    vgen = datagen.flow_from_directory(val, target_size=(64,64), class_mode='sparse')

    model = build_emotion_model()
    model.fit(tgen, validation_data=vgen, epochs=args.epochs)
    os.makedirs(args.out, exist_ok=True)
    model.save(os.path.join(args.out, 'emotion_model.h5'))
