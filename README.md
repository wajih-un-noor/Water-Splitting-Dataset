# Water splitting electrocatalyst dataset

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

From the repository root:

```
pip install -r ml/requirements.txt
python ml/clean.py
python ml/final_model.py
python ml/app.py
```

The last command opens the prediction page at http://127.0.0.1:8000.

## Licence

Code: MIT (see `LICENSE`). Data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
If you use the data, please cite this repository (see `CITATION.cff`) and the
original papers.

## Contact

- Muhammad Wajih un Noor Abbasi
- Pakistan Institute of Engineering and Applied Sciences (PIEAS)
- Email: [mwunabbasi04@gmail.com](mailto:mwunabbasi04@gmail.com)
