# Nidorvia

**[Explore the live 3D medical research atlas →](https://nidorvia.vercel.app/)** · [GitHub repository](https://github.com/deepmittal0/Nidorvia)

A local research console for medical imaging, physiological signals, laboratory results and appointment analytics. Includes trained baselines, reproducible evaluations, a FastAPI server and a standalone results viewer.

**Research only.** Several models perform poorly. Outputs are uncalibrated and may be wrong even when a score is near 1. Never use this software for diagnosis, emergency decisions, treatment, forensic conclusions or restricting access to care.

## Project gallery

[![Nidorvia results console](docs/console.png)](https://nidorvia.vercel.app/)

*Local research console with saved evaluations. The [live atlas](https://nidorvia.vercel.app/) is a separate interactive presentation of the research.*

| Medical imaging | Heart, breathing & voice |
|:---:|:---:|
| ![Retinal imaging visualization](web/0.jpg) | ![ECG signal visualization](web/1.jpg) |
| Retinal imaging, MRI, skin lesions and chest X-rays | ECG, respiratory audio and speech experiments |
| **Lab & pathology** | **Patient care & health analytics** |
| ![Illustrative red blood cells](web/2.jpg) | ![Aggregate appointment visualization](web/3.jpg) |
| Experimental cell classification and lab range checks | Historical scheduling and no-show analytics |

### Medical AI tools & datasets

![Chest X-ray research illustration](web/4.jpg)

pydicom, MONAI, MedMNIST and reproducible research workflows. Gallery images are atlas artwork, not live diagnostic outputs. See [data, image credits and attribution](docs/DATA.md) and [source coverage](docs/COVERAGE.md).

## Start here

Open **index.html** directly to explore the saved results. To run the models, open a terminal in this folder with Python 3.12. On Windows use `.venv\Scripts\activate` for activation.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_app
python app.py
```

Visit [127.0.0.1:8765](http://127.0.0.1:8765) and choose **Use sample X-ray**. For lab flags, select **Lab ranges** and upload [report.csv](examples/report.csv). The three synthetic markers fall above, within and below their supplied intervals. To save bandwidth on Linux CPU systems, install torch 2.9.1 and torchvision 0.24.1 from the PyTorch CPU wheel index before installing the requirements.

The local server reads uploads in memory and has no cloud inference calls. Keep it on loopback. Use trusted, de-identified files up to 10 MB. Images may contain visible identifiers, including burned-in DICOM text. The viewer does not remove them. Restart from the project root if files are missing.

## What runs

| Area | Live analysis or executable workflow | Limits |
|---|---|---|
| Imaging | Five compact CNNs including the pathology model. PNG/JPEG inputs produce scores and input gradients. MONAI trains binary masks from paired files. | Gradients are sensitivity maps. No validated anatomical localization or pretrained lung or brain tumour weights. |
| Heart, breathing and voice | Beat classification and PCA reconstruction error, audio spectrum, cough and speech benchmarks | MLII at 360 Hz, 180 samples per beat, R peak at index 72. No raw recording diagnosis or general arrhythmia classifier. |
| Lab and pathology | Range comparison, cell image benchmark | Lab input uses CSV and intervals supplied by the lab. Numeric cell labels only. No PDF extraction or bloodstain dating. |
| Patient analytics | LangGraph checklist, grouped tabular evaluation, historical no-show audit | The checklist routes a user-selected urgent concern or requests review. It cannot infer clinical urgency. |
| Tools | pydicom grayscale preview, MONAI U-Net, MedMNIST class metadata and training data loaders | Single-frame uncompressed DICOM only. Optional TotalSegmentator requires a separate setup. |

Nidorvia combines new code with selected source files from eight upstream projects. It does not reproduce every original application. See [coverage of all 29 repositories](docs/COVERAGE.md), [data and attribution](docs/DATA.md) and [source revisions](docs/sources.json). Archived source files retain their licenses and are outside the live execution path.

## Measured results

Balanced accuracy is the unweighted mean of per-class recall. Counts in the dashboard are actual rows by predicted columns. The following runs measure different tasks and should not be ranked against each other.

| Task | Evaluation | Balanced accuracy |
|---|---|---:|
| PneumoniaMNIST | 624 images | 85.26% |
| RetinaMNIST | 400 images | 36.98% |
| DermaMNIST | 2,005 images | 53.12% |
| MRI dementia labels | 1,280 images | 28.41% |
| Cell image labels | 2,000 images | 90.80% |
| ECG N/V | 11,844 beats | 87.76% |
| Cough labels | 968 recordings, 5 folds | 35.81% |
| BenSParX | 900 recordings, 5 folds | 94.33% |
| UCI Parkinsons | 195 recordings, 5 folds | 62.61% |
| UCI diabetes | 520 rows, 5 folds | 88.00% |
| UCI Cleveland heart | 303 rows, 5 folds | 82.31% |
| UCI retinal features | 1,151 rows, 5 folds | 69.21% |
| UCI dermatology | 366 rows, 5 folds | 98.23% |

The first pneumonia run flagged 233 of 234 normal images. [That failure](docs/first-run.json) prompted validation-based checkpoint selection. The replacement missed 15 of 390 positive examples and flagged 60 of 234 normal examples. Because the test set informed redevelopment, independent evaluation is still needed. The MRI model failed to identify all 15 moderate examples. The retinal model never predicted grade 4. Cough classification recognized only 2 of 36 clips labeled COVID-19. ECG reconstruction error achieved AUROC 0.56 for N/V discrimination.

The historical no-show audit used 110,527 rows, with 79,792 training and 8,355 later test bookings for unseen patients. It achieved ROC AUC 0.7706 and average precision 0.2293 against 0.0962 prevalence. Exclusions include overlapping patients and bookings spanning the cutoff. Only scheduling features enter the model. The synthetic appointment example is a separate exercise.

## Reproduce

The following commands use the bundled tables, synthetic masks and model assets. Regeneration overwrites matching output files. The model arrays load without pickle.

```sh
python benchmarks.py
python segment.py
python build.py
```

For optional retraining, review the dataset terms first. The commands below download large files under the ignored external directory. Mirrors can change or restrict access. Results may vary by platform.

```sh
python fetch.py pneumoniamnist retinamnist dermamnist mri
python vision.py external pneumoniamnist retinamnist dermamnist mri
python fetch.py malaria cough ecg
python malaria.py external/malaria.parquet
python audio_features.py external/cough.parquet
python ecg.py external
python fetch.py TimKong21/Medical-Appointment-No-Show-Prediction
python visits.py external/visits.csv
python build.py
```

To retrieve an individual source archive without executing it, pass its owner/repo slug from the manifest to fetch.py. Pinned commits are used when available. Other entries resolve HEAD. Large binary assets may be Git LFS pointers.

### Segmentation

Run `python masks.py external/lung` or `python masks.py external/tumor` with patient-disjoint train and test folders. Each split needs images/ and masks/ with identical PNG filenames and spatial dimensions. Supply grayscale slices and binary masks with zero background. The trainer resizes to 128×128 and writes masks and weights to predictions/ inside the dataset folder. Use different folders for different tasks. Only synthetic shape tests were run. The separate MONAI phantom task achieved 0.9296 pooled Dice on eight generated circles. Neither result measures medical performance.

For optional 3D CT, install TotalSegmentator in a separate environment and run `python segment.py scan.nii.gz output_folder`. This untested integration uses the fast CPU path. Review its model terms and network behavior before using it. The first run may fetch weights.

## Repository structure

- **app.py**, **dashboard.template**, **build.py** provide the server and viewer.
- **vision.py**, **malaria.py**, **masks.py**, **segment.py** handle imaging.
- **ecg.py**, **audio_features.py**, **benchmarks.py**, **visits.py** implement signal and table analysis.
- **outputs/** contains measured JSON results and trained model arrays.
- **data/** and **examples/** contain attributed research tables and demonstration inputs.
- **upstream/** holds selected reference files. These may have legacy dependencies or missing sibling modules. Do not run them as part of setup.

## Nidorvia research atlas

The public-facing site lives in [web](web/). Run `python -m http.server 8080 --directory web` and visit http://localhost:8080. For Cloudflare Pages, deploy only the contents of web with no build command. The local API, model files and patient-level tables stay outside that directory.

Enter with a click, swipe or scroll. Rotate with the arrow keys and open a card for its film, results and credits. Search matches keywords locally. About describes the research scope. The pause control also stops the decorative animation.

The five silent loops show a RetinaMNIST image, an MIT-BIH trace, simulated cells, rounded no-show prevalence and a PneumoniaMNIST image. See [attribution](docs/DATA.md). Film credits appear with each result. The atlas presents saved metrics from outputs and does not run clinical inference. The lettermark, particle field and spine illustration were created for Nidorvia.
