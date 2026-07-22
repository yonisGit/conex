# ConEx: Human-Interpretable Saliency Maps via Concept-Aware Attribution [ICML 2026]

[![Paper](https://img.shields.io/badge/Paper-ICML26-blue)](https://openreview.net/pdf?id=J3px2jN4pM)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Introduction
Many visual explanation methods in computer vision highlight pixel importance but struggle to link these low-level cues to semantically meaningful concepts, limiting their interpretability and trustworthiness. We introduce Concept-based Explanations (ConEx), a novel framework that bridges saliency visualization with concept-based reasoning to provide both localized and global interpretability. ConEx automatically discovers class-specific concepts and represents them through concept activation vectors (CAVs), learned without manual supervision using an architecture-specific masking mechanism that reduces noise introduced by the segmentation masks to enhance concept purity. Locally, ConEx generates saliency maps that reveal where each concept appears in the image and how it contributes to the prediction; globally, it identifies the most influential concepts for each class. To evaluate the reliability of these learned concepts, we propose two complementary metrics, Vector-Concept Match (VCM) and Concept-Class Match (CCM), that quantify concept alignment and enable direct comparison with existing methods. Extensive experiments across diverse datasets and architectures demonstrate that ConEx achieves state-of-the-art performance on faithfulness, segmentation, and concept-quality benchmarks. Human studies further confirm that the discovered concepts are interpretable, distinctive, and aligned with human understanding. Overall, ConEx advances the field toward truly interpretable and concept-grounded explanations in vision models. 

## Producing Classification Saliency Maps
Examples for applying ConEx provided in the ```main.py```.

To generate saliency maps after adjustments, run the following command:
```
python main.py
```


### ViT models weight files:
- ViT-B [Link to download](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth)
- ViT-S [Link to download](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/vit_small_p16_224-15ec54c9.pth)


## Credits
For comparison, we used the following implementations of code from git repositories:
- https://github.com/Trustworthy-ML-Lab/Label-free-CBM
- https://github.com/kaifishr/PyTorchRelevancePropagation


## Citing our work
Please cite our work if you use it in your research:
```
@inproceedings{
elisha2026conex,
title={ConEx: Human-Interpretable Saliency Maps via Concept-Aware Attribution},
author={Yehonatan Elisha and Oren Barkan and Ziv Weiss Haddad and Noam Koenigstein},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=J3px2jN4pM}
}
```

