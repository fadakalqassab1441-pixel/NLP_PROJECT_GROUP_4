# Spam or Not? TF-IDF vs. Pretrained Sentence Embeddings on Obfuscated SMS Messages
ARTI 501 Natural Language Processing, Group 4 (Term 1, 2026/2027)
Fadak Alqassab, Kawthar Althunayan, Fajer Alshammari, Aalya Almusabeh

**Question:** Which method detects obfuscated (misspelled or character-substituted) spam more reliably:
TF-IDF + logistic regression, or pretrained sentence embeddings (all-MiniLM-L6-v2) + logistic regression?
Both are measured by accuracy and macro F1 on the same test set.

**Extension – smart text normalization:** a preprocessing component that detects obfuscated words and turns them
back into normal words ("Fr33" → "Free", "Cl@im" → "Claim"). The notebook tests whether it improves both models.
The normalizer uses only the training-set vocabulary, and the trained models are not retrained.

## How to run (Google Colab)
1. Open `Group4_SMS_Spam_Obfuscation.ipynb` in Colab (File → Open notebook → GitHub, paste the repo link).
2. `Runtime → Run all`. A CPU runtime is enough; a full run takes about 4–8 minutes.
   - The notebook uses `data/SMSSpamCollection` if it is present. Otherwise it downloads the dataset from UCI.
   - The all-MiniLM-L6-v2 weights are downloaded automatically from Hugging Face.
3. Change `my_message` in section 11 (**Try it**) to classify a new SMS. The models and the normalizer are loaded
   from `models/`, so nothing is retrained.

Local Jupyter: `pip install -r requirements.txt`, then `jupyter notebook`.

## Files
| Path | Content |
|---|---|
| `Group4_SMS_Spam_Obfuscation.ipynb` | Main notebook: Setup, Data, Obfuscation, Method 1, Method 2, Smart normalization, Results, Error analysis, Try it, Sources |
| `data/SMSSpamCollection` | UCI SMS Spam Collection (Almeida et al., 2011; CC BY 4.0) |
| `data/test_obfuscated.csv` | Created by the notebook: original vs. obfuscated test messages |
| `results/` | Created by the notebook: metrics, normalizer check, significance tests, figures, error lists |
| `models/` | Created by the notebook: saved models, normalizer vocabulary and `config.json` (chosen settings, versions) |

## Reproducibility
Every random step uses seed 42: the split, the obfuscation and both classifiers. Exact duplicates are removed before
the 70/15/15 stratified split, and the notebook checks that no message appears in two splits. `C` is chosen for both
methods from the same grid `[0.01, 0.1, 1, 10, 100]` by macro F1 on the development set. The normalizer is built from
training messages only. The test set is used only for the final comparison.

## Credits
Dataset: Almeida, Gómez Hidalgo & Yamakami (2011). Encoder: Reimers & Gurevych (2019), sentence-transformers/all-MiniLM-L6-v2.
Normalizer candidate-generation idea: P. Norvig, "How to Write a Spelling Corrector" (2007).
Libraries: scikit-learn, sentence-transformers, PyTorch, pandas, NumPy, SciPy, Matplotlib.
AI assistance: parts of the code were drafted with Claude (Anthropic). The team reviewed and tested all code.
