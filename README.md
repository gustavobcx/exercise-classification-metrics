# Manual Implementation of Classification Metrics: MNIST Case Study

This project was created specifically for a bootcamp activity and to practice my knowledge. It is part of the [Coding The Future BairesDev - Machine Learning Practitioner bootcamp](https://www.dio.me/bootcamp/coding-the-future-baires-dev-machine-learning-practitioner).

In this project, we will calculate the main metrics used to evaluate data classification models, such as accuracy, sensitivity (recall), specificity, precision, and F-score.

To obtain the values of TP, TN, FP, and FN, we need to choose a confusion matrix as the basis for the calculations. This matrix can be chosen arbitrarily, since our goal is to understand how each metric works.

## Multiclass evaluation

In multiclass problems, the confusion matrix is a $K \times K$ table (where $K$ is the number of classes) that compares true labels (rows) with predicted labels (columns). The main diagonal represents correct predictions (e.g., class 3 predicted as 3). Values outside the diagonal represent errors (e.g., class 5 predicted as 8). To obtain global metrics, we sum all correct and incorrect predictions in the matrix. For per-class metrics, we treat each class as positive and all others as negative (one-vs-rest), and calculate TP, TN, FP, and FN for that class.

### Example analysis of a confusion matrix

<img src="assets/confusion-matrix-example.png" width="500" />

- The diagonal line from the top-left to the bottom-right shows the True Positives (TP), meaning the percentage of times the model predicted the correct digit.

- Row 2 / Column 8. There is a value of 0.01: 1% of images that were originally digit 2 were incorrectly classified as digit 8. This makes visual sense, since both can have closed or semi-closed curves.

- Row 4 / Column 9. There is a value of 0.01: 1% of the time, the model interpreted a 4 as a 9. This is one of the classic MNIST confusions, due to the top part of the digit being more open or closed.

The conclusion for this example is that the normalized confusion matrix indicates homogeneous performance above 99% across all classes. The residual 1% errors are concentrated in digits with morphological similarities, such as the pair (True: 2, Pred: 8) and the pair (True: 4, Pred: 9).

## Binary evaluation (one-vs-rest) for classic metrics

MNIST is **multiclass** (10 digits: 0 to 9).
Therefore, to use binary metrics such as **Specificity** and directly build the **ROC/AUC Curve**, we transform the problem into **one-vs-rest**:
- **one**: we choose one positive class (here, digit **1**).
- **rest**: we group all other classes (0, 2, 3, 4, 5, 6, 7, 8, 9) as the negative class.
So we evaluate the question: **"is it digit 1 or not?"**

### Metric formulas

For binary evaluation (positive class vs. negative class), we use:

#### Overview

- **Sensitivity (Recall)** = TP / (TP + FN)
- **Specificity** = TN / (FP + TN)
- **Accuracy (ACC)** = (TP + TN) / N = (TP + TN) / (TP + FN + TN + FP)
- **Precision** = TP / (TP + FP)
- **F-score (F1-score)** = 2 × (P × S) / (P + S)

#### Legend
- TP = True Positives
- TN = True Negatives
- FN = False Negatives
- FP = False Positives
- N = Total number of items
- P = Precision
- S = Sensitivity

#### Details

- **Sensitivity (Recall)** = $S = \frac{TP}{(TP + FN)}$
  - **Description:** Calculates the hit rate within the true positive class.
  - **What it analyzes**: The model's ability to "find" all positive cases.
  - **How to interpret:** A high value indicates few false negatives (FN). It is especially important when misclassifying a positive as negative is more serious than generating a false positive.
  - **When to use:** When the cost of a False Negative is critical.
    - Example: Medical diagnosis or fraud detection. It is better to investigate a false alarm than let a disease go unnoticed.

- **Specificity** = $E = \frac{TN}{(FP + TN)}$
  - **Description:** Calculates the hit rate within the true negative class. Among all real negatives, how many the model correctly predicted as negatives.
  - **What it analyzes:** The model's ability to correctly identify negatives.
  - **How to interpret:** A high value indicates few false positives (FP). It is useful when labeling a negative case as positive causes problems.
  - **When to use:** When the cost of a False Positive is high.
    - Example: Spam filtering (you do not want an important email to go to trash) or pregnancy tests.

- **Accuracy (ACC)** = $ACC = \frac{(TP + TN)}{(TP + FN + TN + FP)}$
  - **Description:** Represents overall correct performance (positives and negatives). It is the total proportion of correct predictions considering all classes in the scenario.
  - **What it analyzes:** The total proportion of correct predictions.
  - **How to interpret:** Easy to understand, but it can be misleading in imbalanced datasets. If 95% of your data is "Class A", a model that always predicts "Class A" will have 95% accuracy but be useless for detecting "Class B".
  - **When to use:** Balanced datasets.
    - Example: Movie genre classification.

- **Precision** = $\frac{TP}{(TP + FP)}$
  - **Description:** Calculates the reliability of the model's positive predictions. Among the model's positive predictions, how many are truly positive.
  - **What it analyzes:** "Of all samples the model classified as positive, how many were actually positive?"
  - **How to interpret:** A high value indicates confidence in positive predictions (few FP). Useful when false positives are costly.
  - **When to use:** When the model cannot afford to "guess" and be wrong.
    - Example: Recommendation systems or high-risk investments.

- **F1-score** = $F1Score = 2 \times \frac{(P \times S)}{(P + S)}$
  - **Description:** Harmonic mean between Precision (P) and Sensitivity (S), balancing both metrics.
  - **How to interpret:** A high value indicates a good balance between capturing positives and avoiding false alarms.
  - **When to use:** It is the best metric to compare models when there is class imbalance and you need a balance between avoiding false alarms and capturing positives.
    - Example: Credit card fraud detection, where 99.9% of transactions are legitimate. Accuracy will always be high. F1-Score ensures we capture the 0.1% fraud without blocking all legitimate customers.

### ROC Curve + AUC

The ROC (Receiver Operating Characteristic) curve is a graph that shows the performance of a classification model across all possible decision thresholds.

The ROC curve evaluates a binary classifier by comparing:
- **TPR (True Positive Rate)** = Sensitivity
- **FPR (False Positive Rate)** = 1 − Specificity

Does the model output a probability (e.g., 0.8 or 80%)? If we change the positive threshold from 0.5 to 0.8, the TP and FP results change. The ROC curve plots two axes according to this threshold:

- **Y-axis (Sensitivity/Recall):** True Positive Rate.
- **X-axis (1 - Specificity):** False Positive Rate.

#### What is AUC (Area Under the Curve)?

AUC is literally the area under this curve. It summarizes the entire ROC curve into a single number ranging from 0 to 1.

- **AUC = 1.0:** The model is perfect. It separates the classes perfectly with no errors.
- **AUC = 0.5:** The model is as good as random guessing (coin toss). The curve is a diagonal line.
- **AUC < 0.5:** The model is worse than random (it is "learning" the opposite, inverting the classes).

#### Practical interpretation

The best way to understand AUC is through separation probability:

If we pick one random positive example and one random negative example, AUC is the probability that the model assigns a higher score to the positive example than to the negative one.

#### Why use AUC instead of Accuracy?

- **Threshold-independent:** It evaluates how well the model ranks probabilities, not only whether it got a fixed threshold right (such as 0.5).
- **Robust to imbalance:** Unlike accuracy, AUC is not as easily "fooled" when there are many more negatives than positives.

#### Example: ROC Curve Analysis (Class 1)

<img src="assets/roc-auc.png" width="500" />

The graph shows ideal performance for classifying digit 1, with an **AUC of 1.00**.

- Perfect performance: The curve reaches the ideal operating point $(0,1)$, indicating that the model achieves 100% sensitivity with a 0% false positive rate.
- Discrimination power: The model separates the target class from the others without ambiguity, which is supported by the confusion matrix where digit 1 achieved 100% accuracy.

**A point of attention:**

When a model reaches AUC 1.0 and 100% accuracy for one class, it is worth checking two things:

- Overfitting: The model may have memorized the training data. If this graph is based on test data, congratulations—the model is solid.
- Class simplicity: In MNIST, digit 1 is visually very different from the others (usually just a vertical stroke), which makes this perfect result easier compared to digits like 8 or 9.

**Note: The Dashed Line (Random Classifier)**

This diagonal line represents the performance of a model that makes decisions by chance (like flipping a coin).

The farther the observed line (blue) is from the dashed line (toward the top-left corner), the better the model. In this example, it is at the maximum possible distance.

## Further Reading & References

* **[Google Machine Learning Crash Course - Classification](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall)**: An interactive and visual guide covering Accuracy, Precision, Recall, and the trade-offs between them.
* **[Understanding ROC Curves and AUC](https://towardsdatascience.com/understanding-auc-roc-curve-68b2303cc9c5)**: A comprehensive breakdown of how to interpret model separability and the meaning of the Area Under the Curve.
* **[The Trapezoidal Rule for AUC Calculation](https://en.wikipedia.org/wiki/Trapezoidal_rule)**: Technical background on the numerical integration method used in this project to compute the AUC score.
* **[MNIST Dataset Official Page](http://yann.lecun.com/exdb/mnist/)**: Information about the handwritten digit database, its origins, and standard benchmarks.