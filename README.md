# Water splitting electrocatalyst dataset

A hand curated set of 1,140 experimental measurements from 149 studies of
electrocatalysts for the hydrogen evolution reaction (HER), oxygen evolution
reaction (OER) and overall water splitting.

Status: work in progress. Please check values against the original source
before using them.

## File

DataSet.xlsx has two sheets:

- DataSet: one row for each catalyst and reaction
- QC_Flags: entries with suspicious or out of range values, and the reason

## What each row records

- Source: paper number, first author, year, journal, DOI or link
- Catalyst: name, material class, synthesis method
- Test conditions: reaction, electrolyte, pH, reference electrode, substrate,
  mass loading
- Activity: overpotential at 10, 50, 100 and 1000 mA cm⁻², onset overpotential,
  Tafel slope, exchange current density, overall cell voltage
- Other: Cdl, ECSA, Rct, stability

## Before you compare values

- The data covers more than one electrolyte: 961 alkaline, 143 acidic,
  17 neutral or other and 19 not stated. Filter by electrolyte first.
- Many high entropy alloys contain noble metals. Separate them if you are
  comparing low cost catalysts.
- Blank cells mean the value was not recorded. Nothing has been estimated.
- Testing conditions differ between studies, including how results were
  corrected and calibrated.
- Some values come from comparison tables in review papers.

## Contact

Open an issue on this repository.

I left out your email, since the page is public. I also left out a licence and co-author names: agree both with Hammad, Umer and your supervisor first.

"Nothing has been estimated" comes from the old manuscript, and I haven't checked values against the source papers. Keep that line only if it's true.
