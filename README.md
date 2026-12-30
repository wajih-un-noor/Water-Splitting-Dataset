# Water splitting electrocatalyst dataset

*Research Project | Data Curation*

<p align="right"><strong><a href="https://www.pieas.edu.pk/">PIEAS</a></strong></p>

A hand curated set of experimental measurements from 149 studies of
electrocatalysts for the hydrogen evolution reaction (HER), oxygen evolution
reaction (OER) and overall water splitting, with a first machine learning
baseline.

Status: work in progress. Please check values against the original source
before using them.

![HER overpotential by material class](figures/her_eta10_by_class.png)

## Files

| File | What it is |
|---|---|
| `DataSet.xlsx` | The dataset: 1,126 rows. |
| `ml/` | Cleaning scripts, the HER model and a small local prediction app. |
| `figures/` | The figure above and the script that draws it. |

## What each row records

- Source: paper number, first author, year, journal, DOI or link
- Catalyst: name, material class, synthesis method
- Test conditions: reaction, electrolyte, pH, reference electrode, substrate,
  mass loading
- Activity: overpotential at 10, 50, 100 and 1000 mA cm⁻², onset overpotential,
  Tafel slope, exchange current density, overall cell voltage
- Other: Cdl, ECSA, Rct, stability

## Before you compare values

- Filter by electrolyte first. Most rows are alkaline.
- Many high entropy alloys contain noble metals. Separate them if you are
  comparing low cost catalysts.
- Blank cells mean the value was not recorded. Nothing has been estimated.
- Testing conditions differ between studies, including how results were
  corrected and calibrated.
- Some values come from comparison tables in review papers.

## Model results

The model predicts HER overpotential at 10 mA cm⁻² from composition,
electrolyte, substrate, loading and synthesis information. It is scored on
papers it has not seen (462 rows, 95 papers, 40 random splits).

| Method | Average error (mV) |
|---|---|
| Guess the median | 93 |
| Median by noble or non noble metal and electrolyte | 72 |
| Gradient boosting | 64 |

It is a rough screening tool. R² is about 0.30 and it misses many poor
catalysts. OER overpotential and the other properties could not be predicted
better than guessing the median.

## Run it

You need Python 3.9 or newer. Download the repository (Code, then Download ZIP,
or `git clone`), open a terminal in its folder and run these one at a time:

```
python3 -m pip install -r ml/requirements.txt
python3 ml/clean.py
python3 ml/final_model.py
python3 ml/app.py
```

On Windows, type `python` instead of `python3`.

The last command opens the prediction page in your browser, normally at
`http://127.0.0.1:8000`. The page runs on your own computer, so it only works
while that command is running. Press Ctrl+C to stop it.

## Licence

Code: MIT (see `LICENSE`). Data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
a licence that lets anyone reuse the data if they give credit.
If you use the data, please cite this repository (see `CITATION.cff`) and the
original papers.

## Contact

- Muhammad Wajih un Noor Abbasi
- Pakistan Institute of Engineering and Applied Sciences (PIEAS)
- Email: [mwunabbasi04@gmail.com](mailto:mwunabbasi04@gmail.com)
