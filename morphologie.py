import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from scipy import ndimage

# Morphological operations mapping (only for UI labels)
morph_ops = {
    "Top Hat Bright": "tophat",
    "Black Hat Dark": "blackhat",
    "Erosion": "erosion",
    "Dilation": "dilation",
    "Opening": "opening",
    "Closing": "closing"
}

# Pure-NumPy morphology primitives
def pad_image(img, pad):
    return np.pad(img, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)

def dilate(img, kernel, iterations=1):
    out = img.copy()
    k_h, k_w = kernel.shape
    pad = k_h // 2
    for _ in range(iterations):
        padded = pad_image(out, pad)
        new = np.zeros_like(out)
        for y in range(out.shape[0]):
            for x in range(out.shape[1]):
                window = padded[y:y+k_h, x:x+k_w]
                new[y, x] = np.max(window[kernel == 1])
        out = new
    return out

def erode(img, kernel, iterations=1):
    out = img.copy()
    k_h, k_w = kernel.shape
    pad = k_h // 2
    for _ in range(iterations):
        padded = pad_image(out, pad)
        new = np.zeros_like(out)
        for y in range(out.shape[0]):
            for x in range(out.shape[1]):
                window = padded[y:y+k_h, x:x+k_w]
                new[y, x] = np.min(window[kernel == 1])
        out = new
    return out

def opening(img, kernel, iterations=1):
    return dilate(erode(img, kernel, iterations), kernel, iterations)

def closing(img, kernel, iterations=1):
    return erode(dilate(img, kernel, iterations), kernel, iterations)

def top_hat(img, kernel, iterations=1):
    opened = opening(img, kernel, iterations)
    diff = img.astype(np.int16) - opened.astype(np.int16)
    return np.clip(diff, 0, 255).astype(np.uint8)

def black_hat(img, kernel, iterations=1):
    closed = closing(img, kernel, iterations)
    diff = closed.astype(np.int16) - img.astype(np.int16)
    return np.clip(diff, 0, 255).astype(np.uint8)

# Pure-NumPy filtering + noise

def pad_image(img, pad):
    return np.pad(img, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)


def mean_filter(img, ksize=3):
    out = np.zeros_like(img)
    pad = ksize // 2
    padded = pad_image(img, pad)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            window = padded[y:y+ksize, x:x+ksize]
            out[y, x] = np.mean(window).astype(np.uint8)
    return out


def gaussian_kernel(ksize=5, sigma=1.0):
    ax = np.arange(-ksize // 2 + 1., ksize // 2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel = kernel / np.sum(kernel)
    return kernel


def gaussian_filter(img, ksize=5, sigma=1.0):
    out = np.zeros_like(img, dtype=np.uint8)
    pad = ksize // 2
    padded = pad_image(img, pad)
    kernel = gaussian_kernel(ksize, sigma)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            window = padded[y:y+ksize, x:x+ksize]
            value = np.sum(window * kernel)
            out[y, x] = np.clip(value, 0, 255)
    return out


def median_filter(img, ksize=3):
    out = np.zeros_like(img)
    pad = ksize // 2
    padded = pad_image(img, pad)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            window = padded[y:y+ksize, x:x+ksize]
            out[y, x] = np.median(window)
    return out


def add_salt_pepper_noise(img, amount=0.04, salt_vs_pepper=0.5):
    out = img.copy()
    num_pixels = img.size
    num_salt = np.ceil(amount * num_pixels * salt_vs_pepper).astype(int)
    num_pepper = np.ceil(amount * num_pixels * (1.0 - salt_vs_pepper)).astype(int)

    coords = [np.random.randint(0, i, num_salt) for i in img.shape]
    out[coords[0], coords[1]] = 255
    coords = [np.random.randint(0, i, num_pepper) for i in img.shape]
    out[coords[0], coords[1]] = 0
    return out


def add_gaussian_noise(img, mean=0, sigma=25):
    noise = np.random.normal(mean, sigma, img.shape)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


# GUI setup
root = tk.Tk()
root.title("Morphological Operators")
root.geometry("900x600")

# Variables
selected_image_path = tk.StringVar()
threshold_var = tk.IntVar(value=127)
operation_var = tk.StringVar(value="Top Hat Bright")
struct_var = tk.StringVar(value="3*3 block pattern")
iteration_var = tk.IntVar(value=1)
noise_var = tk.StringVar(value="None")
filter_var = tk.StringVar(value="Auto")
stats_var = tk.StringVar(value="Objects: 0 | Mean area: 0")

# Load image
def load_image():
    path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
    if not path:
        return

    selected_image_path.set(path)

    if path.lower().endswith((".tif", ".tiff")):
        try:
            import tifffile as tiff
            img = tiff.imread(path)
        except Exception as ex:
            messagebox.showerror("Load error", f"Cannot read TIFF file: {ex}")
            return

        # handle channel/stack data
        if img.ndim == 3:
            if img.shape[0] in (3, 4):
                img = np.transpose(img, (1, 2, 0))
            if img.shape[2] > 1:
                img = np.mean(img, axis=2)
        img = img.astype(np.float32)
        img = (255 * (img - img.min()) / (img.ptp() + 1e-9)).astype(np.uint8)
    else:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    display_images(img, img)  # show original side by side with itself initially

# Apply morphological operation
def run_operation():
    if not selected_image_path.get():
        return
    img = cv2.imread(selected_image_path.get(), cv2.IMREAD_GRAYSCALE)

    # Noise insertion (if requested)
    selected_noise = noise_var.get()
    if selected_noise == "Poivre et Sel":
        img = add_salt_pepper_noise(img, amount=0.04)
    elif selected_noise == "Gaussien":
        img = add_gaussian_noise(img, mean=0, sigma=15)
    elif selected_noise == "Moyenneur":
        # For 'Moyenneur' bruit we add small Gaussian noise and then average
        img = add_gaussian_noise(img, mean=0, sigma=10)

    # Filtering (based on user selection)
    selected_filter = filter_var.get()
    if selected_filter == "Median":
        img = median_filter(img, ksize=3)
    elif selected_filter == "Gaussian":
        img = gaussian_filter(img, ksize=5, sigma=1.0)
    elif selected_filter == "Mean":
        img = mean_filter(img, ksize=3)
    elif selected_filter == "Auto":
        if selected_noise == "Poivre et Sel":
            img = median_filter(img, ksize=3)
        elif selected_noise == "Gaussien":
            img = gaussian_filter(img, ksize=5, sigma=1.0)
        elif selected_noise == "Moyenneur":
            img = mean_filter(img, ksize=3)
        else:
            pass

    # Thresholding
    _, img_thresh = cv2.threshold(img, threshold_var.get(), 255, cv2.THRESH_BINARY)

    # Structuring element (3x3 block)
    kernel = np.ones((3, 3), dtype=np.uint8)
    op = morph_ops[operation_var.get()]
    ite = iteration_var.get()

    if op == "erosion":
        result = erode(img_thresh, kernel, ite)
    elif op == "dilation":
        result = dilate(img_thresh, kernel, ite)
    elif op == "opening":
        result = opening(img_thresh, kernel, ite)
    elif op == "closing":
        result = closing(img_thresh, kernel, ite)
    elif op == "tophat":
        result = top_hat(img_thresh, kernel, ite)
    elif op == "blackhat":
        result = black_hat(img_thresh, kernel, ite)
    else:
        result = img_thresh.copy()

    # Feature extraction for bioinformatics context
    labels, num_objects = ndimage.label(result > 0)
    if num_objects > 0:
        areas = ndimage.sum(result > 0, labels, range(1, num_objects + 1))
        mean_area = float(np.mean(areas))
    else:
        mean_area = 0.0

    stats_var.set(f"Objects: {num_objects} | Mean area: {mean_area:.1f}")

    display_images(img, result)

# Display images side by side
def display_images(img1, img2):
    for widget in frame_imgs.winfo_children():
        widget.destroy()
    
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img1, cmap="gray")
    axes[0].set_title("Input: original")
    axes[0].axis("off")
    
    axes[1].imshow(img2, cmap="gray")
    axes[1].set_title("Output image")
    axes[1].axis("off")
    
    canvas = FigureCanvasTkAgg(fig, master=frame_imgs)
    canvas.draw()
    canvas.get_tk_widget().pack()

# Widgets
tk.Button(root, text="Load Image", command=load_image).pack(pady=5)
tk.Label(root, text="Threshold:").pack()
tk.Entry(root, textvariable=threshold_var).pack()
tk.Label(root, text="Operation:").pack()
ttk.Combobox(root, textvariable=operation_var, values=list(morph_ops.keys())).pack()

tk.Label(root, text="Noise type:").pack()
ttk.Combobox(root, textvariable=noise_var, values=["None", "Poivre et Sel", "Gaussien", "Moyenneur"]).pack()

# The filter selection is kept for compatibility; auto-chosen by noise type.
tk.Label(root, text="Filter mode:").pack()
ttk.Combobox(root, textvariable=filter_var, values=["Auto", "Median", "Gaussian", "Mean"]).pack()

# CGFloat number of morphological iterations.
tk.Label(root, text="Iteration:").pack()
tk.Spinbox(root, from_=1, to=10, textvariable=iteration_var).pack()

# Execute
tk.Button(root, text="Run", command=run_operation).pack(pady=5)

tk.Label(root, textvariable=stats_var).pack(pady=5)

frame_imgs = tk.Frame(root)
frame_imgs.pack(fill="both", expand=True)

root.mainloop()
