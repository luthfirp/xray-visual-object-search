# X-Ray Visual Object Search

**Prohibited Item Detection in Baggage Images**

An interactive computer vision application for detecting and inspecting potentially prohibited items in X-ray baggage images. Developed as an individual Computer Vision course project, it combines a fine-tuned Ultralytics YOLO26n detector with a local Streamlit interface.

Unlike a detector that only overlays bounding boxes, this application allows users to select an individual detected object and inspect its details interactively.

## Features

- Upload an X-ray baggage image and detect multiple objects across 12 supported categories.
- Display detected objects with bounding boxes, class labels, and confidence scores.
- Click a bounding box to highlight the selected object and inspect its details.
- Clear the selection to return to the full detection view.
- Explore saved training curves, test metrics, per-class results, confusion matrices, and confidence-threshold analysis on the **Model Performance** page.
- Run the application locally without a cloud deployment.

The object search is based on selecting detected instances, not natural-language visual grounding or visual question answering.

## System workflow

```mermaid
flowchart TD
    A[Upload X-ray image] --> B[YOLO26n inference]
    B --> C[Filter predictions: confidence 0.30]
    C --> D[Display detected objects]
    D --> E[Click a bounding box]
    E --> F[Highlight selected object and display details]
    F --> G[Clear selection]
    G --> D
```

## Dataset

The final detector was trained on **SPXray**, a balanced X-ray baggage dataset constructed from PIDray and SIXray. The supplied YOLO-format split was retained.

| Split | Images | Annotated objects | Images with multiple objects |
| --- | ---: | ---: | ---: |
| Train | 10,982 | 14,413 | 2,368 |
| Validation | 1,373 | 1,794 | 285 |
| Test | 1,373 | 1,824 | 307 |
| **Total** | **13,728** | **18,031** | **2,960** |

Supported categories (in dataset class-ID order): Baton, Plier, Hammer, Powerbank, Scissors, Wrench, Gun, Bullet, Sprayer, Handcuffs, Knife, and Lighter.

The class names follow the dataset annotations; they do not constitute a universal legal list of prohibited items.

- Dataset: [SPXray on Science Data Bank](https://www.scidb.cn/en/detail?dataSetId=7c9623f830cc42bd823ba6b09a100fb4)
- Dataset DOI: [10.57760/sciencedb.29791](https://doi.org/10.57760/sciencedb.29791)
- Associated paper: [Balanced X-ray Security Dataset and Enhanced YOLO for Contraband Detection](https://doi.org/10.1038/s41597-025-06322-9)

Early experiments used a five-class Roboflow/Kaggle dataset and PIDray. SPXray was selected for the final implementation because it offers balanced training annotations and multi-object scenes, and produced more consistent results across classes in the project's experiments. The results from different datasets are not directly comparable benchmarks.

## Model and training configuration

| Parameter | Configuration |
| --- | --- |
| Model | Ultralytics YOLO26n |
| Initialization | Pretrained YOLO26n weights |
| Task | Object detection |
| Input size | 640 × 640 |
| Epochs | 50 |
| Batch size | 12 |
| Optimizer setting | `auto` |
| Early stopping patience | 15 |
| Data loader workers | 2 |
| Automatic mixed precision | Enabled |
| Scale augmentation | 0.5 |
| Random seed | 42 |
| Application confidence threshold | 0.30 |
| Training GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM) |
| Training duration | Approximately 2 h 7 min |
| Final checkpoint | `models/spxray_yolo26n_best.pt` (approximately 5 MB) |

## Evaluation results

### Standard test evaluation

Reported by Ultralytics on the SPXray test split (1,373 images and 1,824 annotated instances).

| Precision | Recall | mAP@50 | mAP@50:95 |
| ---: | ---: | ---: | ---: |
| 91.31% | 86.99% | 91.36% | 74.89% |

### Application operating point (confidence = 0.30)

The following class-macro averages were calculated from the test confusion matrix, assigning equal weight to each category.

| Macro precision | Macro recall | Macro F1-score |
| ---: | ---: | ---: |
| 89.92% | 87.29% | 88.52% |

The 0.30 confidence threshold was selected during exploratory evaluation to substantially reduce unmatched background predictions while retaining useful detection recall. The resulting confusion matrix contained 146 background-to-object predictions, compared with 17,460 in the default evaluation matrix. The exact confidence setting used for the original default matrix was not recorded.

These confusion-matrix metrics measure a fixed operating point and should not be treated as interchangeable with the precision, recall, and AP reported by the standard Ultralytics validation procedure. The operating threshold was explored using test results; a separate unseen dataset would be needed for an independent post-tuning performance estimate.

The Model Performance page reads stored evaluation assets rather than re-evaluating the detector whenever the page is opened.

## Project structure

```text
xray-visual-object-search/
├── .streamlit/                 # Streamlit configuration
├── app/
│   ├── assets/
│   │   ├── evaluation/          # Saved metrics, plots, and metadata
│   │   └── style.css
│   ├── components/             # Reusable UI components
│   ├── core/                   # Detection logic
│   ├── utils/                  # Helper functions
│   ├── views/                  # Application pages
│   ├── app.py                  # Streamlit entry point
│   └── config.py
├── models/                     # Final model checkpoint, when available
├── src/
│   ├── check_env.py
│   ├── inspect_spxray.py
│   ├── visualize_spxray.py
│   ├── train_spxray.py
│   ├── evaluate_spxray.py
│   └── visualize_spxray_threshold.py
├── .gitignore
├── LICENSE
├── README.md
├── THIRD_PARTY_NOTICES.md
├── requirements.txt
└── SPXray.yaml
```

Local-only directories such as `.venv/`, `dataset/`, `runs/`, and `archive/` are excluded from version control. The tree lists the main project files rather than every helper or test file.

## Installation and setup

### Prerequisites

- Python **3.14.10** (development environment).
- Git, or a ZIP download of this repository.
- A compatible PyTorch build. The original training environment used Python on Windows, PyTorch 2.15.0 and TorchVision 0.29.2 with CUDA 13.2 wheels.
- An NVIDIA GPU with a compatible driver is recommended for training. CPU inference may be possible if supported by the selected device configuration, but was not independently tested here.

### 1. Obtain the repository

Clone this repository using the HTTPS URL from GitHub's **Code** menu, or download and extract its ZIP archive. Open PowerShell or a terminal in the project root, where `requirements.txt` and `SPXray.yaml` are located.

### 2. Create a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Linux/macOS (if using a compatible environment):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install PyTorch and the remaining dependencies

Choose **one** PyTorch installation option appropriate for your machine.

**NVIDIA GPU (CUDA 13.2, matching the original training environment):**

```bash
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
```

**CPU (for a compatible CPU-only environment):**

```bash
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

Refer to the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) if a compatible wheel is unavailable for your operating system, Python version, or hardware.

Install the remaining project dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
python src/check_env.py
```

The requirements file should list the standard package requirements without embedding an inline CUDA index argument on a package line. Install the appropriate PyTorch variant separately as shown above.

### 4. Prepare the trained checkpoint

The application expects the final SPXray-trained checkpoint at:

```text
models/spxray_yolo26n_best.pt
```

If the checkpoint is included in the repository, no additional model training is required. If not, obtain an authorized copy or follow the optional training workflow below and place the resulting checkpoint at this path. The generic pretrained `yolo26n.pt` is not a substitute for the fine-tuned SPXray model.

## Running the application

From the project root, with the virtual environment active and the checkpoint in place:

```bash
python -m streamlit run app/app.py
```

Open the local URL displayed in the terminal (normally http://localhost:8501).

1. Open the detection page and upload an X-ray baggage image you are authorized to use.
2. Run detection and review the detected objects.
3. Click a bounding box to focus on a specific object and view its details.
4. Clear the selection to view all detections again.
5. Open **Model Performance** to inspect stored training and test results.

The full SPXray dataset is not required to perform inference. Stop the application with `Ctrl+C` in the terminal.

## Optional: retrain and evaluate the model

### Prepare SPXray

Download SPXray from the [official dataset record](https://doi.org/10.57760/sciencedb.29791), subject to its access and usage conditions. Extract the data into the following local directory structure:

```text
dataset/
└── SPXray/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

The included `SPXray.yaml` specifies the dataset location, splits, and class names. Preserve the supplied splits and class-ID mapping.

### Inspect the dataset

```bash
python src/inspect_spxray.py
python src/visualize_spxray.py
```

### Train

```bash
python src/train_spxray.py
```

Review the training script's device and model settings before running it. The pretrained `yolo26n.pt` may need to be downloaded from Ultralytics during the first training run.

After training, locate the generated `best.pt` (typically under `runs/detect/`) and copy it to `models/spxray_yolo26n_best.pt`. This replaces the current application checkpoint; keep a backup if needed.

### Evaluate

```bash
python src/evaluate_spxray.py
python src/visualize_spxray_threshold.py
```

Check the model path and evaluation parameters in these scripts. To reflect a new checkpoint on the Model Performance page, regenerate or update the corresponding saved metrics, plots, and model metadata in `app/assets/evaluation/`. Merely replacing the checkpoint does not update these stored results.

## Limitations

- Detection can miss or misclassify objects, especially in overlapping or unfamiliar X-ray scenes.
- Performance is not uniform across categories; Plier, Scissors, Knife, and Lighter have comparatively lower recall in the final test evaluation.
- The dataset used for the final experiment consists of images with annotated target objects. False-alarm behavior on entirely target-free images has not been independently established.
- Confidence scores are model prediction scores, not guarantees that a reported object is present.
- The application is a coursework prototype and is not a certified security-screening system or a substitute for a trained human inspector.

## Author

**Luthfi Pratama**  
Individual project — Computer Vision coursework

## License and acknowledgements

Project-authored software is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE).

Third-party datasets, software, model weights, and other materials retain their applicable terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and data-use information.

Acknowledgements to the developers of Ultralytics YOLO, Streamlit, Streamlit Image Coordinates, and the authors and maintainers of SPXray, PIDray, and SIXray.
