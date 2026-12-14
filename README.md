# Semantic change detection on Darwin's letters

This repository contains code for detecting semantic change from the letters contained in the collection of the Darwin Correspondence Project (https://www.darwinproject.ac.uk/). The code was developed by Barbara McGillivray.


## Initialisation

conda create -n darwin-env python=3.9

conda activate darwin-env

conda install -c conda-forge jupyter pip

pip install spacy==3.5.4 pydantic==1.10.13

pip install numpy==1.24.4

pip install spacy==3.5.4 gensim==4.3.0 smart-open==6.3.0 pathy==0.11.0 scikit-learn==1.2.2 matplotlib lxml seaborn statsmodels

jupyter notebook

# Main code

Semantic_change_Darwin_Word2Vec.ipynb calculates semantic change scores using static embeddings over three periods: 1822-1859, 1860-1870 and 1871-1882 (Section 4 of the paper). The word frequencies used to filter the change scores are taken from the models before alignment, because the alignment reorders the vocabulary.

Semantic_change_Darwin_BERT.ipynb calculates semantic change scores using BERT embeddings (Section 6 of the paper).

Semantic_change_RSC_comparison.ipynb trains static embeddings on the Royal Society Corpus (RSC 6.0 Open) for the same three periods and compares the change scores of selected Darwin words with their scores in the RSC. The RSC files are available from https://fedora.clarin-d.uni-saarland.de/rsc_v6/access.html under a CC BY-NC-SA 4.0 licence and are not included in this repository.

letters_to_publications/ contains the pipeline that matches Darwin's letters to his published works using a fine-tuned Mistral-7B model converted into an encoder with LLM2Vec (Section 7 of the paper, code by Sean Lyons). See letters_to_publications/README.md for the stages, data and setup.

# Archive

archive/ contains earlier versions of the code that the paper does not use: two analyses with two time periods (Semantic_change_Darwin_BMcG_old.ipynb and Semantic_change_Darwin_BMcG_2bins.ipynb), a script exported from an earlier notebook (semantic_change_darwin_bmcg.py) and the 2021 corpus processing notebooks (archive/old/). In the two-period notebooks the word frequencies are read from the models after alignment, so their frequency filters are not reliable.
