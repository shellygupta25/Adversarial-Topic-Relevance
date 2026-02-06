# Cross-Domain Topic Relevance Prediction

This repository contains a **semi-supervised framework for cross-domain topic relevance prediction** across social media platforms, specifically **Twitter and Reddit**.

The approach combines **weak supervision**, **BERT-based representations**, and **adversarial domain adaptation** to transfer relevance knowledge from a labeled source domain (Twitter) to an unlabeled target domain (Reddit).

---

## Overview

Given a topic, its description, and a post, the goal is to predict whether the post is relevant to the topic.

* **Twitter** posts are treated as the source domain with available relevance labels
* **Reddit** posts are treated as the target domain with no ground-truth labels
* Weak labels for Reddit are generated using keyword-based heuristics
* The model learns domain-invariant relevance representations using adversarial training

---

## Methodology

The framework consists of:

* **Text Representations**

  * Topic and topic description encoded using BERT
  * Posts encoded using BERTweet (for Twitter and Reddit)

* **Neural Relevance Model**

  * Embeddings are combined and passed through a neural network to predict topic relevance

* **Adversarial Domain Adaptation**

  * A Domain-Adversarial Neural Network (DANN) is used
  * The model:

    * Minimizes relevance prediction loss
    * Maximizes domain classification loss
  * This encourages learning domain-invariant features

---

## Datasets

* **TREC dataset** (Twitter): used as the labeled source domain
* **Reddit dataset** (collected by the authors): used as the unlabeled target domain

Note: Due to data licensing and privacy constraints, datasets are not included in this repository. The code assumes preprocessed data in the specified format.

---

## Training Pipeline

1. Preprocess topics, descriptions, and posts
2. Generate weak labels for Reddit using keyword-based heuristics
3. Extract BERT and BERTweet embeddings
4. Train the relevance model jointly with the domain discriminator
5. Optimize relevance accuracy while enforcing domain invariance via adversarial loss

---

## Citation

If you use this code or build upon this work, **please cite our paper**:

```
@inproceedings{gupta2024tweets,
  title={From Tweets to Reddit: Leveraging Semi-supervised Domain Adaptation for Improving Data Filtering},
  author={Gupta, Shelly and Alshehri, Jumanah and Hai, Ameen Abdel and Otudi, Hussain and Obradovic, Zoran},
  booktitle={IFIP International Conference on Artificial Intelligence Applications and Innovations},
  pages={290--304},
  year={2024},
  organization={Springer}
}
```

Paper link:
[https://link.springer.com/chapter/10.1007/978-3-031-63223-5_22](https://link.springer.com/chapter/10.1007/978-3-031-63223-5_22)
[PDF](https://dabi.temple.edu/external/zoran/papers/Shelly_AIAI_paper_2024.pdf).

---

## Notes

* This repository is intended for research and educational purposes
* The implementation focuses on methodology clarity rather than dataset distribution
* Feel free to open issues for questions or reproducibility discussions

---

