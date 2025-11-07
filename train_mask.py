import os, argparse
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model_utils import build_mask_model

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=8)
    args = p.parse_args()

    train = os.path.join(args.data_dir, 'train')
    val = os.path.join(args.data_dir, 'val')
    datagen = ImageDataGenerator(rescale=1./255, horizontal_flip=True)
    tgen = datagen.flow_from_directory(train, target_size=(128,128), class_mode='binary')
    vgen = datagen.flow_from_directory(val, target_size=(128,128), class_mode='binary')

    model = build_mask_model()
    model.fit(tgen, validation_data=vgen, epochs=args.epochs)
    os.makedirs(args.out, exist_ok=True)
    model.save(os.path.join(args.out, 'mask_model.h5'))
