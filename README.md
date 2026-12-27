# COVID-19 Tweet Clustering with GSDMM

The notebook preprocesses COVID-19 tweet text with tokenization, stop-word removal, n-grams, and spaCy lemmatization, then clusters the documents with GSDMM. It uses pandas, NumPy, Gensim, spaCy, NLTK, and GSDMM, and writes `ClusteredTweets.csv`.

## Data and run

It reads `Corona.csv` from `/kaggle/input/covid-19-tweets-for-sentiment-analysis/`; the dataset is not included. Open the notebook in Kaggle with that dataset attached. The notebook installs GSDMM and requires spaCy's `en_core_web_sm` model. There is no dependency manifest.
