# Third-Party Notices and Attribution

X-Ray Visual Object Search is an individual Computer Vision coursework project by Luthfi Pratama. This notice identifies the major third-party models, datasets, and software used during development.

The repository's [AGPL-3.0 license](LICENSE) applies to project-authored software. It does not grant rights to third-party datasets or other material beyond the terms provided by their respective rights holders.

## 1. Object detection model

### Ultralytics YOLO26n

- **Provider:** Ultralytics
- **Source:** https://github.com/ultralytics/ultralytics
- **Documentation:** https://docs.ultralytics.com/models/yolo26/
- **License information:** https://www.ultralytics.com/license
- **License text:** https://github.com/ultralytics/ultralytics/blob/main/LICENSE
- **Default license:** GNU Affero General Public License v3.0 (AGPL-3.0)
- **Original pretrained checkpoint:** `yolo26n.pt`
- **Project-trained checkpoint:** `models/spxray_yolo26n_best.pt`

The project fine-tunes the pretrained YOLO26n detector on SPXray for 12-class X-ray baggage object detection. Ultralytics identifies its trained models and training software as AGPL-3.0 licensed by default.

The project does not claim authorship of the original YOLO architecture or the pretrained weights. Distribution of the fine-tuned checkpoint must also respect any applicable dataset terms. This notice does not establish that the dataset providers have granted permission to redistribute the checkpoint.

## 2. Datasets

### SPXray — final training and evaluation dataset

- **Associated publication:** Zhang, S., Zhu, D., Yung, K., & Ip, A. W. H. (2025). *Balanced X-ray Security Dataset and Enhanced YOLO for Contraband Detection*. Scientific Data, 12, 2041.
- **Publication DOI:** https://doi.org/10.1038/s41597-025-06322-9
- **Dataset DOI:** https://doi.org/10.57760/sciencedb.29791
- **Official data record:** https://www.scidb.cn/en/detail?dataSetId=7c9623f830cc42bd823ba6b09a100fb4
- **Use in this project:** Final model training, validation, and testing using the supplied splits and YOLO-format annotations.
- **License:** CC0 1.0 Universal (Public Domain Dedication)
- **License URL:** https://creativecommons.org/publicdomain/zero/1.0/

SPXray was constructed from PIDray and SIXray. The dataset is credited to its original authors and contributing dataset providers. The SPXray dataset is listed under CC0 1.0 Universal on Science Data Bank. Attribution to the original authors is retained for academic integrity and reproducibility.
Third-party rights and applicable upstream dataset terms remain respected.

### PIDray — upstream source and earlier experiments

- **Associated publication:** *Towards Real-World Prohibited Item Detection: A Large-Scale X-ray Benchmark*. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2021.
- **Official repository:** https://github.com/lutao2021/PIDray
- **Use in this project:** Earlier model-development experiments and an upstream source of SPXray.

Credit belongs to the original PIDray authors and dataset providers. In earlier experiments, annotations were converted from COCO format to YOLO format and the training data was partitioned into training and validation subsets. These changes did not transfer ownership of the original data. Consult the original dataset's access and usage terms; no independent redistribution license is claimed here.

### SIXray — upstream source

- **Associated publication:** Miao, C., Xie, L., Wan, F., Su, C., Liu, H., Jiao, J., & Ye, Q. (2019). *SIXray: A Large-Scale Security Inspection X-ray Benchmark for Prohibited Item Discovery in Overlapping Images*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
- **Official repository and dataset terms:** https://github.com/MeioJane/SIXray
- **Rights holder credited by the official repository:** Pattern Recognition and Intelligent System Development Laboratory, University of Chinese Academy of Sciences (UCAS-PRISDL).
- **Use in this project:** An upstream source of SPXray.

The original SIXray dataset terms limit its images and annotations to academic use and prohibit commercial use. These restrictions are distinct from the software license of this project.

### X-ray Baggage Detection — early experimental dataset

- **Creator credited by Roboflow:** Malek
- **Source:** https://universe.roboflow.com/malek-mhnrl/x-ray-baggage-detection/dataset/1
- **Version:** 1 (April 2022)
- **Listed license:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **License:** https://creativecommons.org/licenses/by/4.0/
- **Use in this project:** Initial five-class detection experiments; not used to train the final SPXray checkpoint.

The initial dataset was obtained through a Kaggle distribution of the X-ray baggage data. The Roboflow source is credited here as the identified upstream dataset. Class names were assigned manually for the initial experiments. Any republished material would require verification of the source and applicable attribution conditions.

## 3. Third-party software

The project depends on the following separately maintained packages. Their source code is not relicensed by this project. Refer to the license information for the exact installed version of each package, including its bundled notices and dependencies.

| Package | Role | Upstream project or license information |
| --- | --- | --- |
| Ultralytics | Model training, evaluation, and inference | https://github.com/ultralytics/ultralytics |
| PyTorch | Deep learning framework | https://github.com/pytorch/pytorch |
| TorchVision | Computer vision utilities | https://github.com/pytorch/vision |
| Streamlit | Local application interface | https://github.com/streamlit/streamlit |
| Streamlit Image Coordinates | Click-coordinate handling | https://github.com/blackary/streamlit-image-coordinates |
| OpenCV-Python | Image processing | https://github.com/opencv/opencv-python |
| Pillow | Image loading and manipulation | https://github.com/python-pillow/Pillow |
| NumPy | Numerical computation | https://github.com/numpy/numpy |
| pandas | Evaluation data processing | https://github.com/pandas-dev/pandas |
| Matplotlib | Dataset visualization and plots | https://github.com/matplotlib/matplotlib |
| Plotly | Interactive evaluation charts | https://github.com/plotly/plotly.py |
| PyYAML | YAML configuration parsing | https://github.com/yaml/pyyaml |

See `requirements.txt` for the project's dependency specifications. Additional transitive dependencies installed by the above packages are subject to their own licenses.

## 4. Data and redistribution notice

Raw datasets and annotations should be obtained from their official providers and are not intended to be redistributed as part of this repository. Access to publicly downloadable data or an open-access publication does not, by itself, establish permission to redistribute the data.

Evaluation assets containing original dataset imagery (for example, annotated test-image montages), dataset-derived visual samples, or model checkpoints must be reviewed against applicable terms before publication. Aggregate numerical results and project-generated charts that do not reproduce restricted source imagery can be used to document the experiments.

This project is intended for educational and research demonstration purposes. No claim of affiliation with, endorsement by, or certification from the original model or dataset providers is made.
