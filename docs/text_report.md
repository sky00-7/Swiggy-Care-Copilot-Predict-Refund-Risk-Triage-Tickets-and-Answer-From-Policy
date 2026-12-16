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


