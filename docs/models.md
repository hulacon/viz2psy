# Models

viz2psy provides wrappers for computational models covering memorability, emotion, semantics, captioning, low-level statistics, and visual attention.

## Overview

| Model | Output | Category | Description |
|-------|--------|----------|-------------|
| `resmem` | 1 score | Memory | Image memorability prediction |
| `emonet` | 20 scores | Emotion | Emotion category probabilities |
| `clip` | 512 dims | Semantics | Vision-language embeddings (OpenCLIP) |
| `ebind` | 1024 dims | Semantics | Cross-modal EBind embeddings (shared image–text–audio space) |
| `caption` | 1 caption | Captioning | Natural language image captions (BLIP) |
| `dinov2` | 768 dims | Semantics | Self-supervised visual features |
| `vgg19` | 15,656 dims | Hierarchy | Layerwise ImageNet VGG19 channel means (generic CNN control) |
| `gist` | 512 dims | Scene | Spatial envelope descriptor |
| `places` | 467 scores | Scene | Scene categories + attributes |
| `llstat` | 17 scores | Low-level | Color, contrast, edges, etc. |
| `saliency` | 576 dims | Attention | Fixation density prediction |
| `aesthetics` | 1 score | Quality | Image aesthetic quality |
| `yolo` | 85 scores | Objects | Object detection counts |
| `oasis` | 2 scores | Emotion | Mean viewer valence and arousal |
| `pose` | 8 scores | People | Position in depth, facing, closest pair |
| `moten` | 83 scores | Motion | Motion energy (video only) |
| `vjepa2` | 1024 dims | Video | Video embeddings (video only) |

---

## Memory

### resmem

Predicts how memorable an image is to human observers.

- **Output**: Single `resmem_memorability` score (0-1)
- **Model**: ResMem CNN trained on LaMem dataset
- **Reference**: Needell, C. D., & Bainbridge, W. A. (2022). Embracing new techniques in deep learning for estimating image memorability. *Computational Brain & Behavior*.

```python
from viz2psy.models.resmem import ResMemModel
model = ResMemModel()
```

---

## Emotion

### emonet

Predicts emotion category probabilities for images.

- **Output**: 20 emotion probabilities (`emonet_adoration` to `emonet_surprise`, sum to 1)
- **Categories**: Adoration, Aesthetic Appreciation, Amusement, Anxiety, Awe, Boredom, Confusion, Craving, Disgust, Empathic Pain, Entrancement, Excitement, Fear, Horror, Interest, Joy, Romance, Sadness, Sexual Desire, Surprise (columns are lowercase with the `emonet_` prefix, e.g. `emonet_empathic_pain`)
- **Model**: EmoNet CNN trained on emotion-labeled images
- **Reference**: Kragel, P. A., et al. (2019). Emotion schemas are embedded in the human visual system. *Science Advances*.

```python
from viz2psy.models.emonet import EmoNetModel
model = EmoNetModel()
```

### context_affect

Visually inferred valence and arousal of an on-screen character, as observers judge it from context plus character.

- **Output**: `context_affect_valence`, `context_affect_arousal` (VEATIC's [-1, 1] scale; linear output, not clipped)
- **Model**: ridge probe on the frozen, L2-normalised CLIP ViT-L-14 (OpenAI) image embedding (the backbone `aesthetics` uses), trained on VEATIC's per-frame consensus ratings
- **Construct**: VEATIC raters tracked one cued character in silent clips (inferential emotion tracking). On uncued footage the probe reads the salient character or the scene context. It is **not** the viewer's felt emotion, and frames with no person, and still photographs, are outside its training domain
- **Rating delay**: continuous ratings trail the picture by the raters' reaction time. Per dimension, the ratings are shifted back by a delay chosen with the ridge alpha by CCC in grouped cross-validation (the AVEC 2016 baseline's procedure). The delay and alpha are recorded in the sidecar's `preprocessing.probe`
- **Weights are not shipped.** VEATIC's ratings are released for research use. Build the weights once from the public data:

  ```bash
  python scripts/train_context_affect.py embed --videos VEATIC/videos --out emb/
  python scripts/train_context_affect.py fit --features emb/ --videos VEATIC/videos \
      --ratings VEATIC/rating_averaged --out report/ --write-weights context_affect_v1.npz
  ```

  Then set `VIZ2PSY_CONTEXT_AFFECT_WEIGHTS` to the file, or put it at `<torch hub dir>/viz2psy/context_affect_v1.npz`. Without it, `load()` fails and names both places. Byte-identical VEATIC videos (one clip rated for two characters) are treated as one video with averaged targets, and kept in one CV fold. `--exclude` drops clips, e.g. ones that overlap footage you evaluate on
- **Reference**: Ren, Z., et al. (2024). VEATIC: Video-based Emotion and Affect Tracking in Context Dataset. *WACV 2024*.

```python
from viz2psy.models.context_affect import ContextAffectModel
model = ContextAffectModel()
```

---

### vitl14

The CLIP ViT-L-14 (OpenAI) image embedding that `context_affect` and `experiential` read: 768 dimensions, L2-normalised, on the squashed image (`vitl14_000` … `vitl14_767`; opaque). A head's columns are `table @ W + b` with its weights file's `W` and `b`, so a stored `vitl14` table lets any head on this backbone be applied, or a new one fitted, on CPU without running the backbone again.

```python
from viz2psy.models.vitl14 import ViTL14Model
model = ViTL14Model()
```

---

### experiential

Binder et al. (2016)'s experiential attributes of the object concept an image depicts: how strongly English speakers associate it with each of 65 attributes in 14 domains (vision, sound, upper-limb action, fear, …; 0–6).

- **Output**: `experiential_<attribute>` (e.g. `experiential_vision`, `experiential_upperlimb`), exactly the attributes the weights hold (all 65, or the subset they were trained on); Binder's 0–6 scale, linear output, not clipped
- **Model**: ridge probe per attribute on the frozen, L2-normalised CLIP ViT-L-14 (OpenAI) image embedding, through the same squash-and-embed path as `aesthetics` and `context_affect`
- **Training rows**: every THINGS photograph of a concept whose name is a rated Binder word, each labelled with its concept's ratings; alpha per attribute by 5-fold CV grouped by concept. An attribute trains on the concepts that rated it (Binder did not rate verbs and adjectives on Complexity)
- **Construct**: the attribute profile of the depicted *object*. On a scene or film frame it reads a mixture of what is depicted. It is not a rating of the image, nor of the viewer's experience. Scenes, people-centred frames and text on screen are outside the training domain
- **Weights are not shipped.** The ratings are distributed with a citation request and no licence, so you supply them; THINGS images are licensed for research use. Build the weights once (needs word2psy >= 0.14.0, whose loader reads the ratings):

  ```bash
  python scripts/train_experiential.py embed --ratings WordSet1_Ratings.xlsx \
      --things-zip images_THINGS.zip --password-file password_images.txt --out things_vitl14.npz
  python scripts/train_experiential.py fit --ratings WordSet1_Ratings.xlsx \
      --embeddings things_vitl14.npz [--attributes keep.txt] --write-weights experiential_v1.npz
  ```

  Then set `VIZ2PSY_EXPERIENTIAL_WEIGHTS` to the file, or put it at `<torch hub dir>/viz2psy/experiential_v1.npz`. Without it, `load()` fails and names both places. The images are read inside the zip, never extracted. The sidecar's `preprocessing.probe` records the weights' sha256, columns, alpha and the ratings file's sha256
- **References**: Binder, J. R., et al. (2016). Toward a brain-based componential semantic representation. *Cognitive Neuropsychology*. Hebart, M. N., et al. (2019). THINGS. *PLOS ONE*

```python
from viz2psy.models.experiential import ExperientialModel
model = ExperientialModel()
```

### oasis

The valence and arousal viewers report for an image, on average.

- **Output**: `oasis_valence`, `oasis_arousal` on OASIS's 1–7 scales, linear output, not clipped
- **Model**: ridge probe on the frozen, L2-normalised CLIP ViT-L-14 (OpenAI) image embedding, the same path as `context_affect`
- **Construct**: the average effect of a photograph on US adults recruited online. `context_affect` reads what an on-screen character is inferred to feel instead
- **Weights are not shipped.** OASIS is free for research use and names no licence that covers redistribution. Download `OASIS.zip` from [osf.io/6pnd7](https://osf.io/6pnd7/) and build them once (needs word2psy >= 0.14.0):

  ```bash
  python scripts/train_oasis.py embed --oasis-zip OASIS.zip --out oasis_vitl14.npz
  python scripts/train_oasis.py fit --oasis-zip OASIS.zip --embeddings oasis_vitl14.npz \
      --write-weights oasis_v1.npz
  ```

  Then set `VIZ2PSY_OASIS_WEIGHTS` to the file, or put it at `<torch hub dir>/viz2psy/oasis_v1.npz`. A fifth of the images is held out by series ("Dog 1" … "Dog 31" stay together); the weights file lists them in `held_out`
- **Reference**: Kurdi, B., Lozano, S., & Banaji, M. R. (2017). *Behavior Research Methods*

---

## Semantics

### clip

Extracts vision-language embeddings using OpenCLIP.

- **Output**: 512-dimensional L2-normalized embedding (`clip_000` to `clip_511`)
- **Model**: OpenCLIP ViT-B/32, LAION-2B weights (`laion2b_s34b_b79k`) — not the original OpenAI checkpoint
- **Use cases**: Semantic similarity, zero-shot classification, cross-modal retrieval
- **Cross-modal**: same space as word2psy `clip_text` (identical checkpoint), so image and text embeddings are directly comparable
- **Reference**: Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. *ICML*. Weights: Cherti, M., et al. (2023). Reproducible scaling laws for contrastive language-image learning. *CVPR*.

```python
from viz2psy.models.clip import CLIPModel
model = CLIPModel()
```

### ebind

Extracts cross-modal embeddings from EBind's Perception Encoder vision arm.
Images, video frames, text (word2psy `ebind_text`), and audio (aud2psy
`ebind_audio`) all land in one shared 1024-d space.

- **Output**: 1024-dimensional L2-normalized embedding (`ebind_0000` to `ebind_1023`; fixed-width 4-digit indices)
- **Model**: EBind (`encord-team/ebind-full`, revision-pinned); vision arm is Perception Encoder `PE-Core-L14-336`
- **Install**: requires the `ebind` extra (`pip install "viz2psy[ebind]"` from source); weights are CC-BY-NC-SA 4.0 (non-commercial)
- **Use cases**: cross-modal similarity between images, text, and audio without a projection step
- **Reference**: Broadbent, J., et al. (2025). EBind: A practical approach to space binding. *arXiv:2511.14229*. Bolya, D., et al. (2025). Perception Encoder: The best visual embeddings are not at the output of the network. *NeurIPS*.

```python
from viz2psy.models.ebind import EBindModel
model = EBindModel()
```

---

## Captioning

### caption

Generates natural language captions describing image content using BLIP.

- **Output**: Single `caption_text` string column
- **Model**: Salesforce BLIP (large by default)
- **Use cases**: Image description, accessibility, content understanding, metadata
- **Reference**: Li, J., et al. (2022). BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation. *ICML*.

```python
from viz2psy.models.caption import CaptionModel

# Default (large model)
model = CaptionModel()

# Use smaller/faster base model
model = CaptionModel(model_name="Salesforce/blip-image-captioning-base")
```

Example output:
```
caption_text
"a man playing tennis on a tennis court"
"a sunset over the ocean with palm trees"
"a close up of a red flower with water droplets"
```

### caption_vlm

One English sentence per image or video frame, written by Qwen3-VL-8B-Instruct from a fixed prompt. It sits beside `caption` (BLIP); `caption` keeps its name and defaults.

- **Output**: Single `caption_vlm_text` string column
- **Model**: `Qwen/Qwen3-VL-8B-Instruct` at a pinned Hub revision; `checkpoint` in the sidecar is `<repo>@<revision>`, `model_version` the transformers version (>= 4.57 required)
- **Prompt**: frozen and versioned (`PROMPT_VERSION`, currently `caption-prompt v1`); the sidecar's `preprocessing` record carries the prompt text, its version and the decoding settings. A different prompt is a different feature: change the version with it
- **Input**: shrunk (never enlarged) to at most 768 px on the long side with aspect kept, then the Qwen3-VL processor's default dynamic resolution. Video frames arrive after stage 0 of the framing rule (bars cropped, pixels squared)
- **Decoding**: greedy, at most 64 new tokens, bfloat16, batched with left padding. In bfloat16 a caption can differ with its batch and with the GPU type (about 12 % of frames reword between two H100s, about 34 % between an A100 and an H100), so compare runs at the same `--batch-size` and within one sidecar `device_name`
- **Cost**: about 21 GB of GPU memory; ~30 frames/s on an H100 at batch 32
- **Reference**: as the model card cites: Qwen Team (2025), Qwen3 technical report, arXiv:2505.09388; Bai, S., et al. (2025), Qwen2.5-VL technical report, arXiv:2502.13923.

```python
from viz2psy.models.caption_vlm import CaptionVLMModel

model = CaptionVLMModel()
model.load()
model.predict_batch(frames)  # [{"caption_vlm_text": "..."}, ...]
```

### dinov2

Extracts self-supervised visual features using Meta's DINOv2.

- **Output**: 768-dimensional embedding (`dinov2_000` to `dinov2_767`)
- **Model**: DINOv2 ViT-B/14
- **Use cases**: Visual similarity, transfer learning, scene understanding
- **Reference**: Oquab, M., et al. (2023). DINOv2: Learning robust visual features without supervision. *arXiv*.

```python
from viz2psy.models.dinov2 import DINOv2Model
model = DINOv2Model()
```

### vgg19

Layerwise activations of torchvision's ImageNet VGG19 (`IMAGENET1K_V1`), each
layer reduced to one value per channel by a spatial mean. A generic
hierarchical-CNN control, with two layer sets:

- **All 19 layers, pre-ReLU, at 224 px**: `conv1_1` ... `conv5_4`, `fc6`,
  `fc7`, `fc8` (14,696 values). This is the layer set used for VGG19 feature
  decoding, read before rectification on images rescaled to 224x224.
- **Four block outputs, post-ReLU, at 112 px**: `conv1_2`, `conv2_2`,
  `conv3_3`, `conv4_3` (960 values). These are the VGG block 1-4 embeddings an
  image-to-fMRI encoder reads at 112x112.

- **Output**: `vgg19_<layer>_<NNNN>` (224 px set) and
  `vgg19_<layer>_relu112_<NNNN>` (112 px set); 15,656 columns in all
- **Preprocessing**: the whole image is resized to a square (no crop, aspect
  ratio not preserved), then ImageNet mean/std normalized
- **Reduction**: the spatial mean per channel is this wrapper's choice; the
  full spatial maps are too large to store per image or frame
- **Reference**: Simonyan, K., & Zisserman, A. (2015). Very deep
  convolutional networks for large-scale image recognition. *ICLR 2015*.

```python
from viz2psy.models.vgg19 import VGG19Model, column_names
model = VGG19Model()
```

---

## Scene

### gist

Computes Gabor-based spatial envelope descriptors.

- **Output**: 512-dimensional GIST descriptor (`gist_000` to `gist_511`)
- **Model**: Gabor filter banks at multiple scales and orientations
- **Use cases**: Scene categorization, spatial layout analysis
- **Reference**: Oliva, A., & Torralba, A. (2001). Modeling the shape of the scene: A holistic representation of the spatial envelope. *IJCV*.

```python
from viz2psy.models.gist import GISTModel
model = GISTModel()
```

### places

Predicts scene categories and attributes.

- **Output**:
  - 365 scene category probabilities (`places_000` to `places_364`)
  - 102 SUN attribute scores (`sunattr_000` to `sunattr_101`)
- **Model**: Places365 CNN + SUN Attributes
- **Categories**: Indoor/outdoor scenes (kitchen, beach, office, etc.)
- **Attributes**: Natural, open, enclosed, rugged, etc.
- **Reference**: Zhou, B., et al. (2018). Places: A 10 million image database for scene recognition. *IEEE TPAMI, 40*(6), 1452–1464.

```python
from viz2psy.models.places import PlacesModel
model = PlacesModel()
```

---

## Low-level Statistics

### llstat

Computes low-level image statistics.

- **Output**: 17 statistics including:
  - `llstat_luminance_mean`, `llstat_luminance_std` - Brightness
  - `llstat_rms_contrast` - Root-mean-square contrast
  - `llstat_r_mean`, `llstat_r_std`, `llstat_g_mean`, `llstat_g_std`, `llstat_b_mean`, `llstat_b_std` - RGB channel stats
  - `llstat_lab_l_mean`, `llstat_lab_a_mean`, `llstat_lab_b_mean` - CIELAB color space
  - `llstat_saturation_mean` - Color saturation
  - `llstat_hf_energy`, `llstat_lf_energy` - High/low frequency energy (FFT)
  - `llstat_edge_density` - Canny edge density
  - `llstat_colorfulness` - Hasler & Süsstrunk metric
- **Reference** (colorfulness): Hasler, D., & Suesstrunk, S. E. (2003). Measuring colorfulness in natural images. *SPIE Human Vision and Electronic Imaging VIII*.

```python
from viz2psy.models.llstat import LLStatModel
model = LLStatModel()
```

---

## Visual Attention

### saliency

Predicts where humans are likely to fixate in an image.

- **Output**: 576-dimensional grid (`saliency_00_00` to `saliency_23_23`)
  - 24x24 spatial grid of fixation densities
  - Column naming: `saliency_X_Y` where X=column, Y=row
- **Model**: DeepGaze IIE
- **Note**: Falls back to CPU on Apple Silicon (MPS doesn't support float64)
- **Reference**: Linardos, A., Kümmerer, M., Press, O., & Bethge, M. (2021). DeepGaze IIE: Calibrated prediction in and out-of-domain for state-of-the-art saliency modeling. *ICCV 2021*.

```python
from viz2psy.models.saliency import SaliencyModel
model = SaliencyModel()
```

---

## Image Quality

### aesthetics

Predicts aesthetic quality using the LAION Aesthetics model.

- **Output**: Single `aesthetics_score` (1-10 scale)
- **Model**: CLIP-based aesthetic predictor trained on human ratings
- **Reference**: Schuhmann, C., et al. (2022). LAION-5B: An open large-scale dataset for training next generation image-text models. *NeurIPS*.

```python
from viz2psy.models.aesthetics import AestheticsModel
model = AestheticsModel()
```

---

## Object Detection

### yolo

Detects and counts objects using YOLOv8.

- **Output**: 85 values including:
  - 80 object class counts (`yolo_person`, `yolo_car`, etc.)
  - `yolo_object_count` - Total objects detected
  - `yolo_category_count` - Unique categories present
  - `yolo_object_coverage` - Fraction of image covered by detections
  - `yolo_largest_object_ratio` - Size of largest object relative to image
  - `yolo_mean_confidence` - Average detection confidence
- **Model**: YOLOv8n (nano)
- **Classes**: COCO 80-class object categories
- **Reference**: Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8 (software). https://github.com/ultralytics/ultralytics

```python
from viz2psy.models.yolo import YOLOModel
model = YOLOModel()
```

---

## People

### pose

Where people are in depth, which way they face, and how the closest pair is arranged.

- **Output**: `pose_count`, `pose_body_visible`, `pose_nearest_distance`, `pose_facing_camera`; for pairs, `pose_pair_distance`, `pose_pair_depth_gap`, `pose_pair_facing`, `pose_facing_max`. Distances in metres, facing as a cosine (1 = towards, -1 = away)
- **NaN**: everything but the count without a person, the pair columns without two, the facing columns when too little of the head and shoulders is visible
- **Model**: person boxes from RT-DETR, 17 COCO keypoints from ViTPose+ base, metric depth from Depth Anything V2 Small (indoor); facing is the rotation of a rigid upper body that best fits the keypoints. All three checkpoints are Apache-2.0
- **Limits**: distances are estimates (the focal length is assumed, and the depth model is trained on synthetic indoor scenes and saturates at 20 m). Facing is body and head together, not gaze. People under a tenth of the picture's height are ignored
- **Motivated by**: Qin & Isik (2025), [arXiv:2511.03988](https://arxiv.org/abs/2511.03988)

---

## Video

These models read several frames per row and run on video input only.

### moten

Motion energy: drifting Gabor filters ([pymoten](https://github.com/gallantlab/pymoten)'s default pyramid), averaged over position so the columns do not depend on the aspect ratio.

- **Output**: 83 columns `moten_tf{Hz}_sf{cycles per picture height}_d{direction}`; `log(1 + energy)`, energy in CIE L* units
- **Directions**: 0 = rightward motion, 90 = upward. pymoten 0.1.3's own labels are 180 degrees from this for drifting stimuli, against its documentation; the test suite checks the columns with gratings of known direction
- **Time**: each row averages 0.5 s of responses and reads about 1.2 s of video. At the ends the window moves inside the video. NaN when the video is shorter than one filter (2/3 s)

### vjepa2

V-JEPA 2 ViT-L embedding of the 2 s of video centred on each timestamp: 16 frames, last layer, mean over space-time tokens (`vjepa2_0000` … `vjepa2_1023`; opaque). At the ends the window moves inside the video. NaN when the video is shorter than 2 s.

---

## Adding Custom Models

Create a new model by inheriting from `BaseModel`:

```python
from viz2psy.models.base import BaseModel
from PIL import Image

class MyModel(BaseModel):
    name = "mymodel"

    def load(self):
        """Load model weights. Called once before inference."""
        self.model = load_weights()
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Image.Image) -> dict:
        """Score a single image. Returns {feature_name: value}."""
        tensor = self.preprocess(image)
        with torch.no_grad():
            output = self.model(tensor.to(self.device))
        return {"score": output.item()}

    def predict_batch(self, images: list[Image.Image]) -> list[dict]:
        """Optional: Override for efficient batch processing."""
        return [self.predict(img) for img in images]
```

Key conventions:
- `self.device` is auto-detected (CUDA > MPS > CPU)
- `load()` is called lazily before first inference
- Return flat dicts; use numbered keys for vectors (`feat_000`, `feat_001`, etc.)
