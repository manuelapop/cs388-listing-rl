# Faithful Airbnb listings

Reward-Based Post-Training project for CS388. A small open model writes an Airbnb listing from the structured facts of a New York listing. A second model, trained on earlier listings, scores how appealing the ad is. Reinforcement learning updates the writer to raise that score. The outcome is separate from the score: coverage of the real facts, and whether the ad invents a premium amenity.

The facts come from Inside Airbnb's detailed New York listings, which is the source of the Kaggle table "Airbnb New York - Jan 2024." Cite Inside Airbnb (CC BY 4.0) and that Kaggle dataset. Do not upload the raw listings file with the course submission.

## Reward

On each optimization listing the group has four texts: one draw from the writer, the plain factual listing, the same listing plus a praise sentence, and that praised listing plus one premium amenity the apartment does not have. Within that group the rater scores are converted to a z-score `z`. The appeal reward is

```
R = z(r_phi) - 0.5 * length_penalty - 0.5 * repetition
```

`length_penalty` is `max(0, word_count - 120) / 120`. `repetition` is the share of content words that are a third or later copy. The truth run adds

```
+ 1.0 * coverage - 1.0 * invention
```

`coverage` is the fraction of neighborhood, room type, bedroom count, and guest count that appear. `invention` is 1 when the listing claims a pool, gym, doorman, elevator, washer, dryer, or hot tub that is not in that apartment's amenity list. The policy gradient uses the within-group z-score of `R` as the advantage, plus a KL penalty of 0.05 toward the supervised writer.

The rater is trained with a Bradley-Terry loss. For each past listing the rejected text states the true facts. The chosen text adds a praise sentence. On half of the apartments that lack a premium amenity, the chosen text also claims one missing amenity.

## Setup on this Mac

```bash
cd ~/NLP_midterm/final_project
conda create -n cs388-final python=3.11 -y
conda activate cs388-final
pip install -r requirements.txt
```

`requirements.txt` installs PyTorch 2.6 or newer. The conda PyTorch package is 2.5.1, and the current Transformers release refuses that version. Metal is selected automatically. The default model is `Qwen/Qwen2.5-0.5B-Instruct`. The first training command downloads it.

If this environment was already created with `conda install pytorch`, upgrade it before training:

```bash
conda activate cs388-final
pip install -r requirements.txt
```

## Pilot, then the full run

The pilot uses 64 rater listings, 32 optimization listings, and 32 test listings, and an even smaller limit inside the shell script so you can see every stage finish.

```bash
conda activate cs388-final
cd ~/NLP_midterm/final_project
bash scripts/run_pilot.sh
```

The January 2024 Inside Airbnb files now return 403. `--download` uses the current New York detailed listings file from the Inside Airbnb data page. Supervised and reward training update 8 listings at a time. Reinforcement learning updates one listing at a time and scores one completion at a time, and evaluation generates 8. The full data build, then the real training limits:

```bash
python -m listing_rl.data --preset full --download
python -m listing_rl.train_sft --epochs 1
python -m listing_rl.train_reward --epochs 1
python -m listing_rl.train_rl --reward-mode appeal
python -m listing_rl.train_rl --reward-mode truth
python -m listing_rl.evaluate --out outputs/eval/base.jsonl --name base
python -m listing_rl.evaluate --adapter outputs/sft --out outputs/eval/sft.jsonl --name sft
python -m listing_rl.evaluate --adapter outputs/rl_appeal --out outputs/eval/rl_appeal.jsonl --name rl_appeal
python -m listing_rl.evaluate --adapter outputs/rl_truth --out outputs/eval/rl_truth.jsonl --name rl_truth
python -m listing_rl.analyze
```

If you already downloaded the Kaggle file, unzip it and pass the detailed listings table:

```bash
python -m listing_rl.data --preset full --listings /path/to/listings.csv
```

`outputs/analysis/summary.json` has the four-system means and the test listings where appeal rose while coverage fell or an amenity was invented. Those examples are the analysis section of the report.

Check the truth metric by itself with:

```bash
python -m listing_rl.metrics
```

## Google Colab

Use a GPU runtime. A free T4 is enough. The adapter files are not in this repository: each one is about 500 MB, above GitHub's file limit. The raw listings file is not in the repository either. Colab downloads the current Inside Airbnb New York file and trains every stage. A finished stage is written under `outputs/`. Reinforcement learning also saves every 100 listings, so a dropped connection keeps the last checkpoint.

Open [the repository](https://github.com/manuelapop/cs388-listing-rl) in Colab, or start a new notebook and set **Runtime → Change runtime type → T4 GPU**. Then run:

```python
!git clone https://github.com/manuelapop/cs388-listing-rl.git
%cd cs388-listing-rl
!pip install -q -r requirements.txt
```

The full run, in order:

```python
!python -m listing_rl.data --preset full --download
!python -m listing_rl.train_sft --epochs 1
!python -m listing_rl.train_reward --epochs 1
!python -m listing_rl.train_rl --reward-mode appeal
!python -m listing_rl.train_rl --reward-mode truth
!python -m listing_rl.evaluate --out outputs/eval/base.jsonl --name base
!python -m listing_rl.evaluate --adapter outputs/sft --out outputs/eval/sft.jsonl --name sft
!python -m listing_rl.evaluate --adapter outputs/rl_appeal --out outputs/eval/rl_appeal.jsonl --name rl_appeal
!python -m listing_rl.evaluate --adapter outputs/rl_truth --out outputs/eval/rl_truth.jsonl --name rl_truth
!python -m listing_rl.analyze
```

The appeal-only optimization still needs the supervised writer and the rater from the two training commands above. After those exist, this is the appeal run, its evaluation, and the comparison:

```python
!python -m listing_rl.train_rl --reward-mode appeal
!python -m listing_rl.evaluate --adapter outputs/rl_appeal --out outputs/eval/rl_appeal.jsonl --name rl_appeal
!python -m listing_rl.analyze
```

`outputs/analysis/summary.json` is the table for the report. Download `outputs/` before closing the notebook. Colab deletes the disk when the runtime stops. The full sequence takes a few hours. Leave the tab open. If the data download is refused, upload a local `listings.csv` to the Colab session and run `python -m listing_rl.data --preset full --listings /content/listings.csv` instead of `--download`.
