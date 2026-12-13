# Perseus membership classification

## Usage

Run these commands from the repository root.

| Task | Command |
| --- | --- |
| Generate the classification report | `uv run src/plot_results.py` |
| Compare random and ImageNet initialization across five folds | `uv run src/cross_validate.py --epochs 10` |
| Launch TensorBoard | `uv run tensorboard --logdir results` |

The report uses `Models/perseus_best.pt` and all 335 independent spectroscopic
cutouts. It writes `results/report/report.pdf`. Cross-validation saves each
run in a timestamped directory under `results/cv/`.

## PyTorch workflow

```bash
uv sync
uv run src/train.py --smoke --batch-size 2
uv run src/train.py --pretrained --epochs 10 --output Models/grouped.pt
uv run src/validate.py --checkpoint Models/grouped.pt
uv run src/get_image_cutout.py
uv run src/plot_results.py --checkpoint Models/grouped.pt --output results/grouped
```

Training uses RGB cutouts from `Images/PCC-and-SpecSearch` and the 458 rows in
`Sheets/trainObjects_filtered.csv`. The first of five stratified folds supplies
validation. Sky positions linked within one arcsecond stay together, including
transitive matches. The split retains all rows, so repeated observations can
still carry extra weight within a fold. Seed 42 is the default. The trainer
saves the lowest validation loss and writes TensorBoard events under
`results/runs`. Omit `--pretrained` to start from random weights. The default
checkpoint path is `Models/perseus_best.pt`. Use a separate output path to
preserve an existing checkpoint.

The downloader resumes valid DR16 cutouts in `Images/TestImgsCleaned_5-9-24`.
Use `--dry-run --limit 1` to preview the first URL. Standalone independent
scoring is available through `uv run src/evaluate_independent.py`.

### Reading the report

- The report exports validation and independent predictions alongside PDF and PNG figures.
  Use `--reuse` with the same output directory to redraw from matching CSVs without inference.
- The default membership rule is probability above 0.5. The alternate rule includes
  probabilities at or above the F1-maximizing validation threshold. Validation rows
  within one arcsecond of training are excluded from threshold selection, including
  when using an older checkpoint. The independent test set never selects the cutoff.
- The independent label is 1 for spectroscopic redshift strictly between 0.01 and
  0.033. The comparison uses archived TensorFlow predictions from
  `Sheets/IndependentTestSet_Cleaned.csv` matched by object ID. It reports all spectra
  and the subset with zero spectroscopy warnings. The archived predictions have no
  probability scores. Confusion matrix percentages use the true class as denominator.
- `bins.csv` holds quintile boundaries and counts. Tick labels show median and
  actual members over total objects. Small denominators make rates unstable.
  `errors.csv` and the contact sheets use the default PyTorch cutoff.
  The precision–recall plot reports average precision (AP).

### Comparing initializations

```bash
uv run src/cross_validate.py --epochs 10 --output results/cv/experiment1
uv run src/plot_results.py --checkpoint Models/grouped.pt --output results/grouped --reuse --cv results/cv/experiment1/metrics.csv
uv run tensorboard --logdir results
uv run python -m unittest discover -s tests
```

Choose a new directory for each experiment. Each initialization trains on the same
five grouped splits with a fixed epoch budget. Each held-out prediction comes from
the final epoch. Per-fold CSVs, TensorBoard logs and `metrics.csv` are stored together.
Use the training folds for model selection and reserve independent scoring for the
chosen model. A one-epoch run measures early learning only.

## Original TensorFlow project summary
(Writeup/Masters Project Report will be included in the repo soon)
(Presentation will be added as well)

* Take 5437 objects from [Wittmann et al.](https://iopscience.iop.org/article/10.3847/1538-4365/ab4998) 
* 7 distinct classes from paper - grouped into 2 / binary classification
	* Member 1 (inside Perseus Cluster) or Background 0 (outside/behind PCC)
* Dark/faint objects make for a difficult training set - consider only bright objects, reduces training set
	* r_mag < 19.4
* Some hot pixel images / images where most pixels are red exist - thrown out
	* new training set is 272 images total. 
* Bolster training set by applying rotations for data augmentation
	* (all simple angles on unit circle - 30,45,60,90,120, and so on)
* Fed model grayscale images to train and classify - performance lowered so we are confident in the method including color. 
* Train/test split yields good results, but now we wish to move further out from the center of the PCC where Wittmann et al considered, so we use SDSS SQL queries to obtain more data.
* Use SQL to define selection regions in the Red Sequence and radially outward from the center of the cluster. We notice that stars appear here, even though their photometric flag suggests they are galaxies.
	* Currently trying to find if there are [flags](https://www.sdss4.org/dr16/algorithms/image_quality/) that appear for stars and not galaxies but this is proving difficult
 	* One attempt was to look at the Spectroscopic redshift (z) of the object to discriminate between stars and galaxies' flags but their flags seem mixed
* Ignoring the presence of galaxies classified as stars, adding new data based off of Spectroscopic Redshift to the training set helped bolster model performance against independent new data.
* Confirmed that adding these new objects did in fact yield good results with an independent testset, searching 90 arcmins radially outward from the center of the Perseus Cluster, and subtracting out common objects with training data.

(8/27/24)
* Current steps are to ensure project is reproducible, will include requirements.txt and build steps. Restructuring to implement better practices and formats.
* Was recommended to explore k-fold cross validation for another check of model robustness

```
JPAstro/ (New name may be needed. Below are the most important files in each directory)
├── README.md
├── .gitignore
├── requirements.txt
├── Images/
│   ├── SDSS-png/ (initial 5437 images from Wittmann et al.)
│   ├── rotations-png/ (augmented data to train/test on)
│   │   ├── train/
│   │   ├── test/
│   └── WriteUpFigs/
├── Models/
├── Notebooks/
│   ├── entire-pipeline.ipynb (main notebook/driver)
│   ├── post-training.ipynb 
│   ├── Resnet Model Testing.ipynb
│   ├── flagChecking.ipynb
│   ├── Populate Dataset.ipynb
│   └── brightPairPlots.ipynb
├── Python/
│   ├── perseusResNet50.py
│   └── populateDataset.ipynb
└── SQL/
    ├── pcc_crossmatchQuery.txt
    └── radialSearchNoColor.txt
```
# Installation
## Method 1 uv install
1. Install uv
## Method 2 Tensorflow on GPU via conda
1. Install anaconda 
2. `conda update -n base -c defaults conda`
3. `conda env create -f tensorflow_gpu_modified.yaml`
4. `conda activate tf_gpu_astro`

