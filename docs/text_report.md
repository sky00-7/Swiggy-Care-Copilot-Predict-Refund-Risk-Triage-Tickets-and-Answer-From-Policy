# Text Processing Report

## Five Original Tickets vs. Cleaned Form

| Ticket ID | Original Ticket                                                                 | Cleaned (clean_text)                                              | Preprocessed (preprocess)                            |
|:----------|:--------------------------------------------------------------------------------|:------------------------------------------------------------------|:-----------------------------------------------------|
| T0261     | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent                    | incomplete order deliver raita absent                |
| T0814     | kyc verification is stuck and I cannot continue @support #worstservice          | kyc verification is stuck and i cannot continue                   | kyc verification stick cannot continue               |
| T0695     | the veg biryani was burnt and inedible order #ORD001051                         | the veg biryani was burnt and inedible                            | veg biryani burnt inedible                           |
| T0161     | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT             | got paneer instead of chicken wrong item delivered this is urgent | get paneer instead chicken wrong item deliver urgent |
| T0555     | where is my refund, it has been 4 days since the cancellation                   | where is my refund it has been days since the cancellation        | refund day since cancellation                        |

*Note: `clean_text(s)` and `preprocess(s)` return token lists (`list[str]`); tokens are shown space-joined above for readability.*

## Stemming vs. Lemmatization

- **Chosen technique:** **Lemmatization** (`nltk.stem.WordNetLemmatizer` with `nltk.pos_tag`, following `nltk.corpus.stopwords` removal), compared against **Porter stemming** (`nltk.stem.PorterStemmer`).

| Corpus Word | Ticket | Lemmatization | Stemming (Porter) | Note                                     |
|:------------|:-------|:--------------|:------------------|:-----------------------------------------|
| delivery    | T0130  | delivery      | deliveri          | Keeps valid noun; stemmer gives non-word |
| vegetables  | T0610  | vegetable     | veget             | Normalizes plural to valid singular      |
| awful       | T0720  | awful         | aw                | Avoids over-stemming sentiment word      |

### Why Lemmatization Suits a Care-Routing Task

1. **Valid, interpretable vocabulary:** Customer-care routing classifiers and downstream triage/agent logs (Parts E and F) are far easier to inspect and debug when features stay real English words (`delivery`, `vegetable`, `awful`) instead of truncated pseudo-stems (`deliveri`, `veget`, `aw`).
2. **Protects sentiment and domain meaning:** Care tickets rely on specific complaint adjectives and nouns (`awful`, `delivery`, `unhygienic`); avoiding aggressive suffix chopping prevents over-stemming from distorting important routing cues.
3. **Low cost at ticket scale:** Because support tickets are short (minimum 6 cleaned tokens across all 900 tickets in `data/raw/tickets.csv`), POS-aware lemmatization adds negligible runtime while keeping feature quality higher.

## Bag of Words and TF-IDF Matrices

Both matrices are constructed over the 900 preprocessed tickets (`preprocess` output) using `CountVectorizer` and `TfidfVectorizer`.

| Representation | Vocabulary Size | Matrix Shape | Non-Zero Cells | Zero Cells (%) |
|:---------------|----------------:|:-------------|---------------:|---------------:|
| Bag of Words   |             203 | (900, 203)   |          6,840 |         96.26% |
| TF-IDF         |             203 | (900, 203)   |          6,840 |         96.26% |

## Manual TF-IDF Worked Example (`tfidf_manual`, Base-10 Log)

- **Selected ticket:** `T0630` (`doc_index = 279`, `category = food_quality`)
- **Original text:** `the food was cold and tasted stale when it arrived, also refund shows processed but I have not received it in my bank`
- **Preprocessed tokens (`11` terms):** `food cold taste stale arrive also refund show process receive bank`
- **Target term:** `refund`

### Step-by-Step Arithmetic for `refund`

1. **Term Frequency (`TF`):**
   - Count of `refund` in `T0630` = `1`
   - Total preprocessed terms in `T0630` = `11`
   - `TF = 1 / 11 = 0.090909`
2. **Inverse Document Frequency (`IDF`, base-10 log):**
   - Total documents in corpus (`N`) = `900`
   - Documents containing `refund` (`df`) = `129`
   - `IDF = log10(900 / 129) = log10(6.976744) = 0.843653`
3. **TF-IDF Score:**
   - `TF-IDF = 0.090909 * 0.843653 = 0.076696`

### Five Highest-Scoring Terms in `T0630`

| Rank | Term    | Count | Doc Freq |       TF | IDF (log10) |   TF-IDF |
|-----:|:--------|------:|---------:|---------:|------------:|---------:|
|    1 | stale   |     1 |       24 | 0.090909 |     1.57403 | 0.143094 |
|    2 | process |     1 |       26 | 0.090909 |     1.53927 | 0.139934 |
|    3 | bank    |     1 |       46 | 0.090909 |     1.29148 | 0.117408 |
|    4 | cold    |     1 |       48 | 0.090909 |     1.27300 | 0.115727 |
|    5 | taste   |     1 |       50 | 0.090909 |     1.25527 | 0.114116 |

## Class Balance

Ticket counts across all six categories in `data/raw/tickets.csv` (900 total tickets, balanced at 150 tickets / 16.67% per class):

| category              |   count |
|:----------------------|--------:|
| refund_status         |     150 |
| wrong_or_missing_item |     150 |
| payment_failure       |     150 |
| late_delivery         |     150 |
| app_or_account        |     150 |
| food_quality          |     150 |
| **Total**             | **900** |

## Classifier 1: TF-IDF + Logistic Regression

- **Train / Test Split:** 80 / 20 stratified on `category` (`random_state=42`) — **720** training tickets (`120` per class) and **180** held-out test tickets (`30` per class).
- **Pipeline & Leakage Control:** `TfidfVectorizer` + `LogisticRegression(max_iter=1000, random_state=42)` fitted strictly on preprocessed training tickets (`preprocess`), then evaluated on the test split.
- **Saved Model:** `models/ticket_tfidf_v1.pkl`
- **Macro-F1 (Test Set):** `0.9388`

### Per-Class Test Metrics

| Category              | Precision | Recall |     F1 | Support |
|:----------------------|----------:|-------:|-------:|--------:|
| app_or_account        |    0.9062 | 0.9667 | 0.9355 |      30 |
| food_quality          |    1.0000 | 0.9000 | 0.9474 |      30 |
| late_delivery         |    0.9355 | 0.9667 | 0.9508 |      30 |
| payment_failure       |    0.9355 | 0.9667 | 0.9508 |      30 |
| refund_status         |    0.9310 | 0.9000 | 0.9153 |      30 |
| wrong_or_missing_item |    0.9333 | 0.9333 | 0.9333 |      30 |

### 6 x 6 Confusion Matrix (Test Set)

|                               | Pred: app_or_account | Pred: food_quality | Pred: late_delivery | Pred: payment_failure | Pred: refund_status | Pred: wrong_or_missing_item |
|:------------------------------|---------------------:|-------------------:|--------------------:|----------------------:|--------------------:|----------------------------:|
| Actual: app_or_account        |                   29 |                  0 |                   0 |                     1 |                   0 |                           0 |
| Actual: food_quality          |                    1 |                 27 |                   0 |                     0 |                   1 |                           1 |
| Actual: late_delivery         |                    1 |                  0 |                  29 |                     0 |                   0 |                           0 |
| Actual: payment_failure       |                    0 |                  0 |                   1 |                    29 |                   0 |                           0 |
| Actual: refund_status         |                    1 |                  0 |                   0 |                     1 |                  27 |                           1 |
| Actual: wrong_or_missing_item |                    0 |                  0 |                   1 |                     0 |                   1 |                          28 |

## Classifier 2: Sentence Embeddings + PyTorch MLP

- **Embeddings:** Lightly cleaned tickets (`clean_text`, no stop-word removal or lemmatization) encoded with `all-MiniLM-L6-v2` (`assert embeddings.shape[1] == 384` verified across `(900, 384)`).
- **Split:** Identical 80 / 20 stratified split (`random_state=42`: `720` train / `180` test).
- **Architecture:** `nn.Linear(384, 128)` → `nn.ReLU()` → `nn.Dropout(0.3)` → `nn.Linear(128, 6)` outputting raw logits (`torch.manual_seed(42)`).
- **Loss & Optimizer:** `nn.CrossEntropyLoss()` on raw logits and integer class indices; `AdamW` with learning rate `0.001` (`1e-3`) for `120` epochs using the five-step loop (`zero_grad` → forward pass → loss → `backward` → `step`).
- **Regularization (`Dropout(0.3)` + `AdamW` `weight_decay=0.01`):** Dropping 30% of hidden activations during training plus decoupled L2 weight decay prevents the 384-dim network from memorizing the 720 training tickets or overfitting secondary `"also ..."` distractor clauses; `model.eval()` disables dropout for deterministic test inference.
- **Saved Weights:** `models/ticket_mlp_v1.pt`
- **Macro-F1 (Test Set):** `0.9612`

### Training Loss (Every 10 Epochs)

| Epoch | Training Loss |
|------:|--------------:|
|    10 |        1.6915 |
|    20 |        1.5240 |
|    30 |        1.3014 |
|    40 |        1.0491 |
|    50 |        0.7928 |
|    60 |        0.5852 |
|    70 |        0.4278 |
|    80 |        0.3355 |
|    90 |        0.2653 |
|   100 |        0.2190 |
|   110 |        0.1937 |
|   120 |        0.1672 |

### Per-Class Test Metrics

| Category              | Precision | Recall |     F1 | Support |
|:----------------------|----------:|-------:|-------:|--------:|
| app_or_account        |    0.9091 | 1.0000 | 0.9524 |      30 |
| food_quality          |    1.0000 | 0.9333 | 0.9655 |      30 |
| late_delivery         |    0.9655 | 0.9333 | 0.9492 |      30 |
| payment_failure       |    1.0000 | 1.0000 | 1.0000 |      30 |
| refund_status         |    0.9333 | 0.9333 | 0.9333 |      30 |
| wrong_or_missing_item |    0.9667 | 0.9667 | 0.9667 |      30 |

### 6 x 6 Confusion Matrix (Test Set)

|                               | Pred: app_or_account | Pred: food_quality | Pred: late_delivery | Pred: payment_failure | Pred: refund_status | Pred: wrong_or_missing_item |
|:------------------------------|---------------------:|-------------------:|--------------------:|----------------------:|--------------------:|----------------------------:|
| Actual: app_or_account        |                   30 |                  0 |                   0 |                     0 |                   0 |                           0 |
| Actual: food_quality          |                    1 |                 28 |                   0 |                     0 |                   1 |                           0 |
| Actual: late_delivery         |                    1 |                  0 |                  28 |                     0 |                   1 |                           0 |
| Actual: payment_failure       |                    0 |                  0 |                   0 |                    30 |                   0 |                           0 |
| Actual: refund_status         |                    1 |                  0 |                   0 |                     0 |                  28 |                           1 |
| Actual: wrong_or_missing_item |                    0 |                  0 |                   1 |                     0 |                   0 |                          29 |

### Overfitting & Train-vs-Test Assessment

The training loss drops smoothly and monotonically from `1.6915` at Epoch 10 to `0.1672` at Epoch 120, and in `model.eval()` mode with `torch.no_grad()` the held-out test loss (`0.1450`) stays right in line with the training loss (`0.1471`). Similarly, the training Macro-F1 (`0.9667`, accuracy `96.67%`) exceeds the test Macro-F1 (`0.9612`, accuracy `96.11%`) by only `0.0055`, showing that `Dropout(0.3)` and `AdamW` weight decay (`0.01`) prevent meaningful overfitting and generalize well to unseen tickets.

## Classifier Comparison and Error Analysis

### Classifier 1 vs. Classifier 2 (Test Set F1 Comparison)

| Metric / Category     | Classifier 1 (TF-IDF + LR) | Classifier 2 (MiniLM + MLP) | Delta (C2 - C1) |
|:----------------------|---------------------------:|----------------------------:|----------------:|
| app_or_account        |                     0.9355 |                      0.9524 |         +0.0169 |
| food_quality          |                     0.9474 |                      0.9655 |         +0.0181 |
| late_delivery         |                     0.9508 |                      0.9492 |         -0.0016 |
| payment_failure       |                     0.9508 |                      1.0000 |         +0.0492 |
| refund_status         |                     0.9153 |                      0.9333 |         +0.0180 |
| wrong_or_missing_item |                     0.9333 |                      0.9667 |         +0.0334 |
| **Macro-F1**          |                 **0.9388** |                  **0.9612** |     **+0.0224** |

### Misclassified Test Tickets (All 7 Errors from Classifier 2)

Classifier 2 (`MiniLM + MLP`, the better classifier) made 7 errors on the 180-ticket test split (versus 11 for Classifier 1). All 7 errors are listed below:

| Ticket ID | Classifier                  | Ticket Text                                                                                                                                                                | True Category         | Predicted Category    | Likely Cause                                                                                                                        |
|:----------|:----------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:------------------------------------------------------------------------------------------------------------------------------------|
| T0661     | Classifier 2 (MiniLM + MLP) | food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve                                             | food_quality          | app_or_account        | Second distracting complaint (`"unable to update my delivery address in the application"`) dominates the single-label embedding.    |
| T0010     | Classifier 2 (MiniLM + MLP) | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665                                                | late_delivery         | refund_status         | Second distracting complaint (`"also where is my refund"`) introduces a strong refund cue that overrides the late-delivery opener.  |
| T0596     | Classifier 2 (MiniLM + MLP) | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                                 | refund_status         | wrong_or_missing_item | Second distracting complaint (`"packed the wrong item and forgot the extra side"`) outweighs `"money has not returned"`.            |
| T0514     | Classifier 2 (MiniLM + MLP) | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice               | refund_status         | app_or_account        | Second distracting complaint (`"app crashes every time I open the cart"`) supplies explicit UI failure terms while `"refund"` is absent. |
| T0177     | Classifier 2 (MiniLM + MLP) | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice                | wrong_or_missing_item | late_delivery         | Second distracting complaint (`"delivery partner is taking forever and the tracker is stuck"`) overrides `"not in the package"`.    |
| T0646     | Classifier 2 (MiniLM + MLP) | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                                | food_quality          | refund_status         | Second distracting complaint (`"promised a refund..."`) plus `"arrived"` vocabulary shifts the sentence representation to refund.    |
| T0091     | Classifier 2 (MiniLM + MLP) | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                                         | late_delivery         | app_or_account        | Second distracting complaint (`"promo code field does not load..."`) plus ambiguity of `"stuck"` aligns closer to `app_or_account`. |

### Chosen Classifier for Parts E and F

- **Choice:** **Classifier 2 (`all-MiniLM-L6-v2` + PyTorch MLP, `models/ticket_mlp_v1.pt`)**, exposed through `classify_ticket(text)` in `src/text.py`.
- **Why:**
  1. **Stronger overall and per-queue accuracy:** Beats Classifier 1 by `+0.0224` Macro-F1 (`0.9612` vs. `0.9388`), scoring higher on 5 of 6 classes (including `1.0000` on `payment_failure`) and only `0.0016` below on `late_delivery`.
  2. **Generalizes to unseen phrasing:** Live messages in the agent (Part E) and `/triage` endpoint (Part F) will use paraphrases and synonyms not present in the 720-ticket TF-IDF vocabulary; 384-dimensional MiniLM embeddings capture semantic similarity even when exact keywords differ.
  3. **Shared infrastructure with Part D & E:** `encode_texts()` (`all-MiniLM-L6-v2`) is already loaded for policy retrieval in Parts D and E, so reusing Classifier 2 adds virtually zero extra memory overhead while returning calibrated softmax confidence scores via `classify_ticket(text)`.

*Limitation:* Selecting Classifier 2 (`all-MiniLM-L6-v2` + PyTorch MLP) from this comparison is a decision made on the test set, which uses test-set outcomes and may slightly overstate expected out-of-sample Macro-F1 compared to choosing the routing classifier via cross-validation or a separate validation split.
