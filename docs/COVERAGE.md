# Source coverage

Each row describes the Nidorvia implementation. Selected upstream code is preserved as reference material under its own notices. See sources.json for inspected archive revisions. A null license field means no root LICENSE was recorded in the downloaded archive.

| Source | Coverage |
|---|---|
| [jrieke/cnn-interpretability](https://github.com/jrieke/cnn-interpretability) | Selected BSD code. Separate 2D CNN and gradient map. No ADNI training. |
| [gregwchase/eyenet](https://github.com/gregwchase/eyenet) | Selected MIT code. RetinaMNIST grade model and UCI retinal features. |
| [zsdonghao/u-net-brain-tumor](https://github.com/zsdonghao/u-net-brain-tumor) | Generic paired binary masks only. No BraTS weights or 3D tumour evaluation. |
| [wasserth/TotalSegmentator](https://github.com/wasserth/TotalSegmentator) | Optional Python API adapter. Full model download and CT inference untested. |
| [hahnicity/pytorch-lung-segmentation](https://github.com/hahnicity/pytorch-lung-segmentation) | Selected MIT code. Bundled upstream checkpoints were LFS pointers. Generic mask training only. |
| [MohammadMoataz2/X-rayGuardian](https://github.com/MohammadMoataz2/X-rayGuardian) | README reviewed. Separate pneumonia CNN. Source archive exceeded the download cap. |
| [akkik04/PulmoLens](https://github.com/akkik04/PulmoLens) | GitHub returned 404. No PulmoLens-specific implementation verified. |
| [Otatoess/HAM-skincancer](https://github.com/Otatoess/HAM-skincancer) | Selected MIT code. Separate 7-class DermaMNIST model. |
| [AlessioLucciola/skin-lesion-classification](https://github.com/AlessioLucciola/skin-lesion-classification) | Reference only. Uses the same independent dermatoscopy baseline. |
| [physhik/ecg-mit-bih](https://github.com/physhik/ecg-mit-bih) | Local web app accepts presegmented ECG CSV. No continuous lead viewer. |
| [noahsafar/ECG-Autoencoder](https://github.com/noahsafar/ECG-Autoencoder) | PCA reconstruction baseline instead of the original neural autoencoder. |
| [ywan3223/ecg-heartbeat-classification](https://github.com/ywan3223/ecg-heartbeat-classification) | Independent N/V classifier. Other beat types excluded. |
| [zpforlove/Rene](https://github.com/zpforlove/Rene) | Selected MIT code. Live audio features only. No trained respiratory disease recognition. |
| [Splinter0/CoughCNN](https://github.com/Splinter0/CoughCNN) | Audio spectrum only. No cough event detector. |
| [atsiakkas/covid19_cough_classification](https://github.com/atsiakkas/covid19_cough_classification) | README reviewed. Separate COUGHVID study. Source archive exceeded the download cap. |
| [Riad071/BenSParX](https://github.com/Riad071/BenSParX) | Selected MIT code and feature table. Independent grouped evaluation. |
| [tratom/fcul-dl-project](https://github.com/tratom/fcul-dl-project) | Reference only. UCI and BenSParX features replace the original speech pipeline. |
| [antoniogonzalezai/malaria-detection-CNN](https://github.com/antoniogonzalezai/malaria-detection-CNN) | Independent cell CNN with numeric label outputs. |
| [Debanshu17/ai-lab-report-explainer](https://github.com/Debanshu17/ai-lab-report-explainer) | Range explanations in CSV only. No PDF or LLM service. |
| [mish-sakshi/Lab-Report-Flagger](https://github.com/mish-sakshi/Lab-Report-Flagger) | Local comparisons against supplied intervals. |
| [Navyachhoker/symptom-checker](https://github.com/Navyachhoker/symptom-checker) | LangGraph workflow for manual review. No automatic medical triage. |
| [Manzi-ol/symptom-checker](https://github.com/Manzi-ol/symptom-checker) | Interactive symptom checklist with a manual urgency flag. |
| [its308/HealthSphere](https://github.com/its308/HealthSphere) | README reviewed. UCI diabetes benchmark. Source archive exceeded the download cap. |
| [codedevrosh/multi_disease_prediction](https://github.com/codedevrosh/multi_disease_prediction) | Separate grouped diabetes and heart models. No kidney model. |
| [UMCU-Digital-Health/No_Show](https://github.com/UMCU-Digital-Health/No_Show) | Selected MIT feature and model files. Separate historical audit. |
| [TimKong21/Medical-Appointment-No-Show-Prediction](https://github.com/TimKong21/Medical-Appointment-No-Show-Prediction) | Selected MIT code and a run on the source appointment table. Raw visits excluded. |
| [pydicom/pydicom](https://github.com/pydicom/pydicom) | Installed and tested on synthetic DICOM. |
| [Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI) | Installed and trained on synthetic masks. |
| [MedMNIST/MedMNIST](https://github.com/MedMNIST/MedMNIST) | Installed and used for labels and split checks. Images came from mirrors. |

[Marrone et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8540217/) investigated bloodstain age with colorimetric analysis in a pilot study. The paper is a reading reference only. Nidorvia does not estimate elapsed time from photographs.
