@InProceedings{bdd100k,
    author = {Yu, Fisher and Chen, Haofeng and Wang, Xin and Xian, Wenqi and Chen, Yingying and Liu, Fangchen and Madhavan, Vashisht and Darrell, Trevor},
    title = {BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning},
    booktitle = {The IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
    month = {June},
    year = {2020}
}

source .venv/bin/activate

Built an end-to-end computer vision system for road-scene understanding using BDD100K. The project includes a 3-class drivable-area segmentation pipeline and an object-detection pipeline, with custom PyTorch datasets, training loops, evaluation, checkpointing, and prediction visualization. It is designed like a real applied ML system, combining model training, experiment tracking, data inspection, and deployment-oriented backend tooling.

Python
PyTorch
FiftyOne
MLFlow
FastAPI
Docker

Python
PyTorch
ML models
custom data pipelines
training
evaluation
error analysis
prediction visualization
production-minded structure
backend with FastAPI
experiment tracking with MLflow
deployment with Docker