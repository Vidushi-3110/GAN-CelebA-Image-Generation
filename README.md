# 🧑‍🎨 GAN-Based Face Image Generation using PyTorch

A from-scratch implementation of a **Generative Adversarial Network (GAN)** in PyTorch that learns to generate synthetic human face images by training on the **CelebA (CelebFaces Attributes) dataset**.

The Generator and Discriminator are both simple **fully-connected (dense) networks**, trained adversarially — a great starting point for understanding GAN fundamentals before moving to DCGAN/StyleGAN-style convolutional architectures.

---

## 📌 What is a GAN?

A GAN is made up of two neural networks competing against each other:

- **Generator (G):** Takes random noise and tries to turn it into a realistic-looking face.
- **Discriminator (D):** Looks at an image and tries to guess — is this a *real* CelebA photo, or a *fake* one made by the Generator?

They're trained together. As the Discriminator gets better at catching fakes, the Generator is forced to get better at fooling it. Over many epochs, this back-and-forth pushes the Generator toward producing increasingly realistic faces.

```mermaid
flowchart LR
    Z["Random Noise\n(vector, size 100)"] --> G["Generator"]
    G --> FAKE["Fake Image\n64×64×3"]
    REAL["Real CelebA Image\n64×64×3"] --> D["Discriminator"]
    FAKE --> D
    D --> PRED["Real / Fake\nPrediction (0-1)"]
```

---

## 🗂️ Project Workflow

```mermaid
flowchart TD
    A["1. Load CelebA images\nfrom folder"] --> B["2. Custom Dataset class\n(ImageProcessor)"]
    B --> C["3. Preprocess images\nCrop → Resize 64x64 → Tensor → Normalize -1,1"]
    C --> D["4. DataLoader\nbatch_size=128, shuffle=True"]
    D --> E["5. Build Generator network"]
    D --> F["6. Build Discriminator network"]
    E --> G["7. Define Loss (BCE)\n+ Adam optimizers"]
    F --> G
    G --> H["8. Select device\nMPS > CUDA > CPU"]
    H --> I["9. Training loop\n(adversarial training)"]
    I --> J["10. Generate + visualize\nsample images each epoch"]
    J --> K["11. Trained Generator\nproduces face-like images"]
```

---

## 🏗️ Model Architectures

### Generator

Turns a 100-dimensional noise vector into a 64×64 RGB image.

```mermaid
flowchart TD
    N["Noise Vector (100)"] --> L1["Linear → 256"] --> R1["ReLU"]
    R1 --> L2["Linear → 512"] --> R2["ReLU"]
    R2 --> L3["Linear → 1024"] --> R3["ReLU"]
    R3 --> L4["Linear → 12,288\n(64×64×3)"] --> T["Tanh"]
    T --> IMG["Reshape →\n64×64×3 Image"]
```

### Discriminator

Takes a 64×64 RGB image and outputs a single probability: real (1) or fake (0).

```mermaid
flowchart TD
    IMG["Input Image\n64×64×3"] --> FL["Flatten"]
    FL --> L1["Linear → 1024"] --> R1["LeakyReLU(0.2)"]
    R1 --> L2["Linear → 512"] --> R2["LeakyReLU(0.2)"]
    R2 --> L3["Linear → 256"] --> R3["LeakyReLU(0.2)"]
    R3 --> L4["Linear → 1"] --> S["Sigmoid"]
    S --> OUT["Probability\n(0 = fake, 1 = real)"]
```

---

## 🔁 Training Loop (per batch)

Each batch goes through two separate update steps — first the Discriminator, then the Generator.

```mermaid
flowchart TD
    START(["Get batch of real images"]) --> LBL["Create labels:\nreal=1, fake=0"]
    LBL --> DSTEP["Train Discriminator"]
    DSTEP --> D1["Generate fake images\nfrom random noise"]
    D1 --> D2["D(real_imgs) vs real_labels\n+ D(fake_imgs.detach()) vs fake_labels"]
    D2 --> D3["d_loss = avg(real_loss, fake_loss)"]
    D3 --> D4["Backprop + update\nDiscriminator only"]
    D4 --> GSTEP["Train Generator"]
    GSTEP --> G1["G(noise) → fake_imgs"]
    G1 --> G2["D(fake_imgs) vs real_labels\n(Generator wants D to say 'real')"]
    G2 --> G3["g_loss backprop + update\nGenerator only"]
    G3 --> NEXT{"More batches\nin epoch?"}
    NEXT -->|Yes| START
    NEXT -->|No| SAVE["Save/visualize\ngenerated sample grid"]
```

**Why `.detach()` on fake images during the Discriminator step?**
It cuts the fake images off from the Generator's computation graph, so the Discriminator's backward pass doesn't accidentally update the Generator's weights too. The Generator gets updated separately in its own step.

---

## 📁 Project Structure

```
├── GAN_CelebA.ipynb        # Main notebook (data → model → training → results)
├── img_align_celeba/       # CelebA image folder (not included, see Dataset section)
└── README.md
```

---

## ⚙️ Tech Stack

| Component | Library |
|---|---|
| Deep Learning | PyTorch |
| Image loading & transforms | torchvision, PIL |
| Data handling | torch.utils.data (custom `Dataset`, `DataLoader`) |
| Visualization | Matplotlib |
| Numerical ops | NumPy |

---

## 📊 Key Hyperparameters

| Parameter | Value |
|---|---|
| Noise vector dimension (`z_dim`) | 100 |
| Image size | 64 × 64 × 3 |
| Batch size | 128 |
| Optimizer | Adam (β1=0.5, β2=0.999) |
| Learning rate | 0.0002 |
| Loss function | Binary Cross Entropy (BCE) |
| Epochs | 5 (configurable) |

---

## 📥 Dataset

This notebook uses the **[CelebA dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)** (`img_align_celeba` folder of aligned & cropped face images).

1. Download the `img_align_celeba` folder (available on Kaggle: "CelebFaces Attributes (CelebA) Dataset").
2. Place it in the project root so the path matches:
   ```python
   root_dir_path = "./img_align_celeba"
   ```

> Note: the dataset is large (~200k images), so it is **not included** in this repository.

---

## 🚀 How to Run

1. Clone this repository and open `GAN_CelebA.ipynb` in Jupyter/Colab.
2. Install dependencies:
   ```bash
   pip install torch torchvision matplotlib numpy pillow
   ```
3. Download the CelebA dataset and place it as described above.
4. Run all cells top to bottom. Generated image grids will display after every epoch so you can watch the Generator improve.

---

## 🖼️ Results

- **Early epochs:** the Generator outputs mostly random noise/blobs.
- **Later epochs:** blurry but face-like structures (eyes, skin tone, hair regions) start to emerge.

> GAN training is inherently unstable — output quality depends on architecture, learning rate, batch size, and number of epochs. This is a fully-connected (non-convolutional) GAN, so results are intentionally basic; a DCGAN (with convolutional layers) would produce sharper images.

---

## 🔑 Key Learnings

- Building a custom PyTorch `Dataset` and `DataLoader` for image data.
- Designing symmetric Generator/Discriminator architectures.
- Understanding adversarial (minimax) training and why the two networks are updated in separate steps.
- The role of `.detach()` in preventing unwanted gradient flow.
- Visualizing GAN training progress epoch-by-epoch.

---

## 🔮 Possible Improvements

- Replace fully-connected layers with **convolutional layers** (DCGAN architecture) for sharper images.
- Add **BatchNorm** layers for training stability.
- Track and plot G-loss vs D-loss curves over training.
- Train for more epochs on a GPU for better image quality.
