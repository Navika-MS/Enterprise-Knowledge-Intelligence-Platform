These scripts recreate the sample PDFs in data/samples and the labelled test set in data/eval_dataset.json.
You don't need them to run the app. To use them: pip install reportlab matplotlib, then run from the project folder:

    python scripts/make_sample_pdfs.py data/samples
    python scripts/build_dataset.py
