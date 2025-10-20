"""
Batch Image Color Quantization with KMeans
- Reduces colors of images in a folder and saves outputs
- Shows histogram of dominant colors for the last processed image
Usage:
  python 02_image_color_quant.py input_folder output_folder --k 8
Dependencies: Pillow, numpy, scikit-learn, matplotlib
"""
import sys, os, argparse
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def quantize_image(img: Image.Image, k:int):
    arr = np.array(img.convert("RGB")).reshape(-1, 3)
    kmeans = KMeans(n_clusters=k, n_init=5, random_state=42).fit(arr)
    centers = kmeans.cluster_centers_.astype(np.uint8)
    labels = kmeans.labels_
    new_arr = centers[labels].reshape(np.array(img).shape)
    return Image.fromarray(new_arr), centers, labels

def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_dir"); p.add_argument("output_dir")
    p.add_argument("--k", type=int, default=8)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    last_centers, last_labels = None, None
    for name in os.listdir(args.input_dir):
        if not name.lower().endswith((".png",".jpg",".jpeg",".bmp",".gif")): continue
        path = os.path.join(args.input_dir, name)
        img = Image.open(path)
        out, centers, labels = quantize_image(img, args.k)
        out.save(os.path.join(args.output_dir, f"quant_{name}"))
        last_centers, last_labels = centers, labels
        print("Processed", name)
    if last_centers is not None:
        counts = np.bincount(last_labels, minlength=len(last_centers))
        plt.figure()
        plt.bar(range(len(last_centers)), counts)
        plt.title("Cluster Frequency (last image)")
        plt.xlabel("Cluster index"); plt.ylabel("Pixels")
        plt.show()

if __name__ == "__main__":
    main()
