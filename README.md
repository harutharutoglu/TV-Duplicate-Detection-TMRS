# TV duplicate detection with LSH

Finds product listings of the same TV across four web shops (Amazon, Best Buy,
Newegg, TheNerds) without comparing every pair of products. Candidate pairs are
generated with MinHash and locality-sensitive hashing (LSH), then a rule-based
classifier decides which candidates are duplicates.

Course assignment: Text mining and recommender systems (2026) Author: Harut Harutoglu

## Method

1. **Cleaning** (`src/data.py`): lower-casing, unit normalisation (`27"`, `27-inch`
   and `27 inches` all become `27inch`; `120 Hz` and `120hertz` become `120hz`),
   removal of shop names from titles, and normalisation of the keys of the
   feature maps.
2. **Attributes** (`src/attributes.py`): brand, screen size, refresh rate,
   resolution and TV type, taken from the title and, if missing there, from the
   key-value pairs.
3. **Representation** (`src/representations.py`): each product becomes a set of
   tokens made of standardised attributes (`brand:...`, `size:...`, `hz:...`,
   `res:...`) plus character 3-grams of model-code-like title words (words that
   mix letters and digits; unit tokens such as `1080p` are excluded).
4. **LSH** (`src/lsh.py`): MinHash signatures with 600 hash functions are split
   into bands of `r` rows. Products that agree on all rows of at least one band
   become a candidate pair. The LSH is implemented from scratch.
5. **Classifier** (`src/classifier.py`): a candidate pair is rejected if the two
   products come from the same shop (a shop rarely lists one TV twice; this
   rejects 12 of the 399 true pairs but removes many false candidates), or if
   both products have a known brand, screen size (difference larger than 1.5
   inch), resolution or TV type and these differ. The remaining pairs are
   duplicates if their Jaccard similarity is at least a threshold that is tuned
   on the training split.

## Baselines

- **MSMP** [6]: model words from the title.
- **MSMP+** [7]: model words from the title and from the values, with cleaned
  units.
- **MSMP (clean)** and **MSMP+ (clean)**: the same two methods with the cleaning
  of this project.

All methods generate candidate pairs with their own representation but use the
same scorer (our Jaccard similarity and rules), so the comparison isolates the
effect of the LSH representation. These are our reimplementations of the LSH
step only; the clustering step of the MSM method [5] is not reimplemented.

## Evaluation

- **Bootstrap:** in each round, n products are drawn with replacement. The
  distinct products drawn (about 63% of the data) form the training set, and
  the products not drawn form the test set.
- **Stratified sampling:** the sampling is stratified so that the ratio of true
  duplicate pairs stays the same as in the full data. A draw is repeated if the
  density of true pairs (true pairs divided by all possible pairs) in either the
  training or the test set differs by more than 10% from the density in the full
  data. This prevents an unlucky bootstrap with unusually many or few duplicates.
- **Threshold tuning:** the similarity threshold is tuned on the training set
  (grid from 0.30 to 0.95), then applied unchanged to the test set. The reported
  numbers are averages over the bootstraps on the test set. The training numbers
  are also stored for comparison.
- **Measures:** pair quality (PQ), pair completeness (PC), F1\*, F1, and the
  fraction of comparisons relative to all possible pairs. Varying `r` gives
  different fractions of comparisons.
- **Area under the curve (AUC):** each curve (PC, PQ, F1\* and F1 against the
  fraction of comparisons) is summarised by its area. The area is computed with
  the trapezoid rule over the logarithm (base 10) of the fraction of
  comparisons, which is the axis used in the figures. It is restricted to the
  range of fractions that every method and every bootstrap covers, so all methods
  are compared on the same stretch of the curve, and it is divided by the width
  of that range, so the result is the average height of the curve and lies
  between 0 and 1. The AUC is computed separately for each bootstrap and
  reported as mean and standard deviation. Because all methods use the same
  random splits, the AUCs are also compared pair by pair: for each method the
  difference to our method is reported, together with the share of bootstraps in
  which our method has the larger AUC.


### About `modelID`

The `modelID` field is read in exactly one place (`load_true_pairs` in
`src/data.py`) to build the gold labels for training and evaluation. It is never
used as a feature or by the classifier. Many titles contain the model code as
text (about 82%), so title-based features can contain it. We checked that
removing the field from the data after the labels are built does not change the
results.

## Repository structure

The top folder contains the following files and folders:

- `run_experiments.py` runs all methods and produces the figure and the tables.
- `requirements.txt` lists the Python packages that are needed.
- `data/` is the folder where the dataset `TVs-all-merged.json` must be placed.
  The dataset itself is not included in the repository.
- `src/` contains the code, with one module for each step of the method.

The `src/` folder contains these modules:

- `data.py` loads the data, cleans the text and builds the true pairs.
- `attributes.py` extracts brand, size, refresh rate, resolution and TV type.
- `representations.py` builds our representation and the baseline
  representations.
- `lsh.py` implements MinHash, the banding step and LSH on a subset of products.
- `classifier.py` contains the rules and the Jaccard similarity.
- `evaluation.py` computes PQ, PC, F1\* and F1, runs the stratified bootstrap
  and computes the AUC of the curves and the paired comparison between methods.
- `plotting.py` creates the figures and the summary table.

## Installation and usage

Python 3.9 or newer is required. Install the packages with

```bash
pip install -r requirements.txt
```

Download the dataset `TVs-all-merged.json` (provided with the assignment) and
place it in the `data/` folder. Then run, from the top folder,

```bash
python run_experiments.py
```

The script prints the data checks (1624 products and 399 duplicate pairs), runs
the bootstrap for all methods and saves the figure as `lsh_results_five.png` and
`lsh_results_five.pdf`. It prints three tables: PC, PQ, F1\* and F1 at fixed
fractions of comparisons, the AUC of every method and measure (mean and standard
deviation over the bootstraps), and the paired AUC differences between our
method and each baseline. With 20 bootstraps it takes about 10 minutes.

### Settings

The settings are defined at the top of `run_experiments.py`.

- `R` is the list of numbers of rows per band, which controls the fraction of
  comparisons. The default is 2, 3, 4, 5, 6, 8, 10, 12, 15, 20 and 30. A larger
  `r` makes LSH stricter, so fewer pairs are compared.
- `N_BOOT` is the number of bootstraps. The default is 20.
- `SEED` is the random seed of the bootstrap. The default is 0. The MinHash
  functions use their own seed, 42.

The paths and the number of hash functions (600) can be changed in
`run_experiments.py` and `src/lsh.py`.

## References

- [5] van Bezu, R., Borst, S., Rijkse, R., Verhagen, J., Frasincar, F.,
  Vandic, D.: Multi-component similarity method for Web product duplicate
  detection. In: 30th Symposium on Applied Computing (SAC 2015), pp. 761-768.
  ACM (2015)
- [6] van Dam, I., van Ginkel, G., Kuipers, W., Nijenhuis, N., Vandic, D.,
  Frasincar, F.: Duplicate detection in web shops using LSH to reduce the number
  of computations. In: 31st ACM Symposium on Applied Computing (SAC 2016),
  pp. 772-779. ACM (2016)
- [7] Hartveld, A., van Keulen, M., Mathol, D., van Noort, T., Plaatsman, T.,
  Frasincar, F., Schouten, K.: An LSH-based model-words-driven product duplicate
  detection method. In: 30th International Conference on Advanced Information
  Systems Engineering (CAiSE 2018), Lecture Notes in Computer Science, vol.
  10816, pp. 149-161. Springer (2018)

## License

The MIT license was used for this repository.
