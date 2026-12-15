# MIAAF

**Federated learning for tuberculosis & pneumonia diagnosis**
*Apprentissage fédéré pour l'aide au diagnostic de la tuberculose et de la pneumonie — Centre d'imagerie Tériya, Forum Médical de Bamako, Mali*

Master's thesis project: object detection of TB and pneumonia lesions on chest X-rays while keeping patient images at each imaging site, using federated averaging with [Flower](https://flower.ai).

![Federated learning — centralized topology](docs/images/fl-centralized.png)

## Overview

| | |
|---|---|
| Task | Chest X-ray object detection (TB, pneumonia) |
| Model | Faster R-CNN — ResNet-50 FPN (torchvision) |
| Federated learning | Flower, `FedAvg` + custom `NumPyClient` |
| Data pipeline | DICOM → JPEG → Label Studio (COCO JSON) |
| Baseline | YOLO |

## Results

Faster R-CNN converged slowly with the available data volume:

![Faster R-CNN results](docs/images/results-faster-rcnn.png)

A YOLO baseline was also trained; mAP@50 stayed below 0.5, confirming that dataset size was the main bottleneck:

![YOLO metrics](docs/images/yolo-metrics.png)

## Repository layout

```
src/
├── Extraction/         extract DICOM images
├── convertion/         DICOM → JPEG
├── data_prepocessing/  dataset, transforms, dataloaders
├── model/              Faster R-CNN + ResNet-50 backbone
├── training/           train / evaluate loops
├── inference/          inference
├── utility/            MIAAFDataset
├── fl_server.py        Flower server (FedAvg, 3 rounds)
├── fl_clients.py       Flower client (NumPyClient)
└── main.py             centralized (non-FL) training entry
```

## Usage

```bash
pip install torch torchvision flwr torch-snippets pycocotools opencv-python

python src/main.py       # centralized training
python src/fl_server.py  # federated server  (0.0.0.0:8080)
python src/fl_clients.py # federated client  (127.0.0.1:8080)
```

> Datasets are not included. The code expects `dataset/images/` (JPEG) and `dataset/result.json` (COCO annotations) relative to the working directory.

The full thesis report is available in [`Projet de Memoire.docx`](Projet%20de%20Memoire.docx).

## License

MIT — see [LICENSE](LICENSE).
