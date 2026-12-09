CODE 1 UPDATED: CLASSICAL EEG DETECTION

Extract the complete folder. Open Code1_Updated_Classical_EEG.ipynb in Jupyter.
Keep eeg_reader.py and window_quality.py beside it. Install requirements if needed.
Choose Restart Kernel, then Run All. DATA_DIR and DURATION are in the first code cell.

The notebook includes every mathematical observation, PDF estimation, nested
validation, threshold calibration, ROC/AUC, posterior example and CRLB simulation.
It uses no fitted ML classifier. Code is organized into functions with explanations.
The two helper files only handle EDF reading and the technical quality rule.

features.npz is a checked cache of real patient measurements, not synthetic data.
Delete it to reread EEG. After changing extraction code, delete the cache or update
the version string inside input_signature. Raw patient files are not distributed.
The EDF dataset remains on your Desktop; change DATA_DIR if you move it.

results/ contains anonymized scores, outer/inner comparison tables, split audits,
interval choices, figures, acquisition controls, simulation and a JSON summary.
Saved notebook outputs were executed on the actual recordings. The simulation is
explicitly labelled synthetic; no real EEG result is replaced with simulation.

Use the notes mapping and viva checklist at the beginning/end of the notebook.
Report actual results and uncertainty. Earlier data inspection means exploratory
internal validation, not untouched external confirmation. No grade is guaranteed.

ACTUAL SAVED RESULTS (197 PATIENTS, 5 OUTER FOLDS)
- Mean fold AUC: scalar baseline 0.6082; 19-electrode baseline 0.5282;
  nested selection procedure 0.7013. Its pooled OOF AUC is 0.6978.
- Best descriptive fixed regional Bayesian candidate mean fold AUC 0.7869.
  This is an exploratory comparison result, not the unbiased selected-procedure AUC.
- Eta=1: detection rate 62.6%, false-alarm rate 29.6%, accuracy 66.5%.
- Model NP: detection rate 65.7%, false alarms 36.7% despite its 10% model target.
- Separate calibration NP: detection rate 38.4%, false alarms 12.2%.
- Sampling-rate-only pooled AUC 0.6166; selected EEG AUC among 125-Hz files 0.6578.
  Acquisition differences remain a concern. Only one center is present.

ADDITIONAL FILES
- Code1_Updated_Classical_EEG.py: complete code exported in notebook-cell order;
  running it executes the whole analysis. Use the notebook to read explanations.
- results/observations_*.csv: one patient per row, named mathematical observations
  in columns. Labels are 0=healthy, 1=epileptic. Use these to inspect the PDFs' input.
- results/verification.json: completed numerical and split checks.

The observation CSVs are a convenient export of the supplied executed run. The
notebook regenerates features.npz and its primary results, not these extra CSVs.
