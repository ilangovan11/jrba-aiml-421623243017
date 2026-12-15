
# Task 4 – ML Helper Bug Fixes

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `encode_labels` | Valid answers such as "Yes", " no " and "YES" raise KeyError. | Dictionary lookup used the original value without normalization. | Strip whitespace and convert to lowercase before lookup. | Added tests for mixed case and whitespace. The test failed on "Yes" before the fix and passed afterward. |
| 2 | `split_and_scale` | Test data influences the scaler's mean and standard deviation. | StandardScaler was fitted on the complete dataset before splitting. | Split the data first and fit the scaler only on training rows. | Added a test checking that transformed training features have zero mean. It failed before the fix. |
| 3 | `apply_threshold` | A probability exactly equal to the threshold is classified as negative. | The comparison used `>` instead of `>=`. | Use `p >= threshold`. | Added boundary tests for 0.5 and a custom threshold of 0.3. |
| 4 | `confusion_counts` | False positives and false negatives are counted in the wrong positions. | The actual/predicted conditions for FP and FN were reversed. | Count FP when actual is 0 and predicted is 1; count FN when actual is 1 and predicted is 0. | Added a test with unequal FP and FN counts. It returned `(1, 2, 3, 2)` instead of `(1, 3, 2, 2)`. |
| 5 | `precision_recall` | Division by zero occurs when a denominator is zero. | Precision and recall divided without checking their denominators. | Return 0.0 when the respective denominator is zero. | Added zero-denominator tests. Pytest reproduced a `ZeroDivisionError` before the fix. |
| 6 | `f1` | The result is not the correct F1 score. | The arithmetic mean was used instead of the harmonic mean. | Use `2 * precision * recall / (precision + recall)` and return 0.0 when both are zero. | Added tests expecting 0.6 for inputs 0.75 and 0.5, and 0.0 when either input is zero. |
