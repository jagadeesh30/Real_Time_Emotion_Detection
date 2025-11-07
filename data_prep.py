import os, cv2, argparse
from mtcnn import MTCNN

def process_dir(src_dir, dst_dir, size=128):
    os.makedirs(dst_dir, exist_ok=True)
    detector = MTCNN()
    files = [f for f in os.listdir(src_dir) if f.lower().endswith(('jpg','png','jpeg'))]
    for i, f in enumerate(files):
        img = cv2.imread(os.path.join(src_dir, f))
        if img is None: continue
        results = detector.detect_faces(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for j, r in enumerate(results):
            x, y, w, h = r['box']
            x, y = max(0, x), max(0, y)
            crop = img[y:y+h, x:x+w]
            if crop.size == 0: continue
            crop = cv2.resize(crop, (size, size))
            out_path = os.path.join(dst_dir, f"{os.path.splitext(f)[0]}_{j}.jpg")
            cv2.imwrite(out_path, crop)
        if (i+1)%100==0: print(f"Processed {i+1}/{len(files)}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--dst', required=True)
    p.add_argument('--size', type=int, default=128)
    args = p.parse_args()
    process_dir(args.src, args.dst, args.size)
