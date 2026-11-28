# Review Radar

Review Radar uses a product family's past Amazon reviews to estimate whether its mean rating will fall by at least 0.5 stars in the following 90 days. It also surfaces phrases from low-star reviews whose share of mentions increased. This is a historical ratings experiment. It does not verify defects or monitor live Amazon listings.

## Run in VS Code

1. Open this repository folder in VS Code. Install the Microsoft Python and Jupyter extensions if needed.
2. In the VS Code terminal at the repository root, run the following commands with Python 3.11 or newer. If `python3` points to an older installation, use your Python 3.11+ executable to create the environment.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   On Windows PowerShell, use `py -3 -m venv .venv` and `.venv\Scripts\python.exe -m pip install -r requirements.txt`.

3. Open [the experiment notebook](notebooks/review_radar_experiments.ipynb). Use **Select Kernel → Python Environments** and choose the project's `.venv`.
4. Review the sample limits in the first code cell, then choose **Run All**. For a walkthrough, run the cells individually from top to bottom. Restart the kernel and rerun all cells after changing settings.

## Data and sample size

The source is the **Appliances** category of [Amazon Reviews ’23](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023). The dataset card shows the `raw_review_Appliances` configuration of the scripted dataset loader. Review Radar reads the corresponding [published Appliances JSONL](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/raw/review_categories) directly, one line at a time. This avoids executing a remote loader script and allows the read to stop early. The Appliances file is listed at **929 MB** and contains about **2.1 million** reviews.

- **First experiment:** Up to 100,000 rows or 64 MiB of file content, whichever comes first. The first run requires internet access. Later runs with the same caps reuse the local sample under `data/`.
- **Smaller setup check:** Set `MAX_ROWS = 5_000` and `MAX_MIB = 5`. Exploration can run even if there are too few eligible cases for evaluation.
- **Larger experiment:** Raise both caps deliberately. For example, 200,000 rows and 128 MiB reads up to twice the default file content and creates a separate local cache. The notebook only reads Appliances. Delete a specific cached sample if you need to fetch it again.

## Outputs

- [Experiment log](results/experiment_log.csv) records settings, sample fingerprint, split dates, and evaluation metrics for each evaluated model.
- [Figures](reports/figures/) contains PNGs grouped by the run ID recorded in the CSV. The same figures appear inline when you run the notebook.
- [Data and window helpers](review_radar.py) handle streaming, cleaning, and time windows. The notebook guides the experiment from exploration to model comparison.

A fresh notebook starts with cleared cell outputs. Check the experiment log for completed runs and the matching figure folder. Keep the notebook, source, log, and small PNGs in the repository. Raw review data, caches, and model weights are ignored.

The [verified first run](reports/figures/3d269f37f5b0/) used 100,000 real reviews and evaluated 109 product windows, including 15 declines. Average precision was 0.138 for the baseline, 0.228 for ratings alone, and 0.214 for ratings plus TF-IDF. The text model scored below the ratings-only model on this sample. With only 15 declines, reruns on broader samples will help show how stable the comparison is.

## How to interpret the results

- The first 90 days supply the features. The next 90 days supply the label. The default minimum of 10 reviews per window limits evaluation to consistently reviewed products. Training ends before the first evaluation lookback, so training outcomes are available before the later review histories start.
- The sample follows source file order. Product histories may be incomplete and the sample may differ from the full category. A parent product ID can also combine variants. The same product can occur at several cutoff dates.
- Review ratings can move for many reasons. TF-IDF phrase trends are signals for inspection and can reflect changes in which products received reviews or how much complaint text was available. The model scores are intended for ranking and have not been calibrated as probabilities.
- A Hugging Face Spaces demo is an optional later step after validating the notebook model. The local workflow needs neither a deployment nor an additional GitHub account.
