# Dataset documentation

## Source and attribution

| Item | Value |
|---|---|
| Title | Agricultural Crop Yield in Indian States Dataset |
| Author / publisher | Akshat Gupta (Kaggle user `akshatgupta7`) |
| Original source URL | https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset |
| Kaggle version / last updated | Version 1, 2023-07-17 |
| License | **CC BY-SA 4.0** (shown by the Kaggle dataset metadata API on 2026-12-21) |
| How the file was obtained | No Kaggle credentials were available, so the file was downloaded from the public Hugging Face mirror https://huggingface.co/datasets/light453215/akshatgupta7_crop-yield-in-indian-states-dataset (file `crop_yield.csv`). The mirror itself lists its license as "unknown", so the original Kaggle license above is the one that applies. |
| Integrity check | Kaggle reports a file size of 1,620,945 bytes; the downloaded file has exactly 1,620,945 bytes (only the size was compared). SHA-256: `ab9bc356b1f8107d490376cec24450a0e2906322ad25788ab22fb32537ab1f8f` |
| Access date | 2026-12-21 |
| Raw file in this project | `data/raw/crop_yield.csv` (unmodified) |
| Raw dimensions | 19,689 rows x 10 columns |
| Years | 1997-2020 (2020 has only 37 rows, all from Uttarakhand, so it is a partial year) |
| Aggregation level | One row = one crop x one Indian state/UT x one season x one crop year (state-level totals, **not** farm-level data) |

The Kaggle page does not name the upstream sources. The area/production
structure looks like the Government of India crop statistics (Directorate of
Economics & Statistics, published on data.gov.in), but this could not be verified,
so the Kaggle dataset is cited as the source.

**Redistribution:** CC BY-SA 4.0 allows sharing and adapting the data with
attribution. Adapted data (the cleaned CSV) must be shared under the same
license, with a note that it was changed. Both files may therefore be committed
to a public repository together with this attribution.

## Data dictionary (as documented on Kaggle, with verified notes)

| Column | Meaning | Unit (Kaggle) | Verified notes | Used as model input? |
|---|---|---|---|---|
| Crop | Crop name | - | 55 labels; some have trailing/double spaces (`"Coconut "`, `"Other  Rabi pulses"`) | Yes (one-hot) |
| Crop_Year | Crop year | year | 1997-2020 | No - used for the time-based split |
| Season | Cropping season | - | Autumn, Kharif, Rabi, Summer, Whole Year, Winter (labels padded with spaces) | Yes (one-hot) |
| State | Indian state / UT | - | 30 values | Yes (one-hot) |
| Area | Cultivated area | hectares | 0.5 to 50.8 million; strongly right-skewed | Only through `log_area` and the per-hectare rates |
| Production | Harvested output | metric tonnes | **Not tonnes for every crop** (see below) | **Never** (target leakage) |
| Annual_Rainfall | Annual rainfall | mm | One value per state and year (same for every crop in that state-year) | Yes |
| Fertilizer | Fertilizer used | kg | Equals Area x one national kg/ha rate per year (identical for all crops and states) | Only through `fertilizer_per_hectare` |
| Pesticide | Pesticide used | kg | Equals Area x one national kg/ha rate per year | Only through `pesticide_per_hectare` |
| Yield | Production per unit area | t/ha | Close to Production / Area (median ratio 0.996) but not exact, probably because it was averaged from district values | **Target** |

### Important verified findings

1. **Units differ by crop.** Indian crop statistics report Coconut in *nuts*,
   Cotton(lint) in *bales of 170 kg*, and Jute, Mesta and Sannhemp in
   *bales of 180 kg*. The data confirms this: the median Coconut "yield" is
   about 8,466, which is impossible in t/ha. These crops cannot be pooled with
   t/ha crops, so they were removed. After this, the target is in
   **t/ha (tonnes per hectare)**.
2. **Fertilizer and pesticide are not crop-specific.** For every row,
   `Fertilizer / Area` equals the same national value for that year
   (e.g. 95.17 kg/ha in 1997, 157.91 kg/ha in 2015, 193.61 kg/ha in 2020).
   Pesticide works the same way (0.09-0.38 kg/ha). The model therefore
   cannot learn how *a particular crop* responds to fertilizer. These features
   mainly describe the national input level of a period.
3. **Rainfall is state-level and annual,** not seasonal or field-level.

## Feature coverage against the assignment

| Assignment factor | Feature in this project | Available? |
|---|---|---|
| Rainfall | `Annual_Rainfall` (mm) | Yes (state x year) |
| Temperature | - | **Not available** |
| Humidity | - | **Not available** |
| Soil characteristics | - | **Not available** |
| Fertilizer usage | `fertilizer_per_hectare` (kg/ha) | Partly (national yearly rate) |
| Crop type | `Crop` | Yes (49 crops after cleaning) |
| Cultivated area | `log_area` from `Area` (ha) | Yes |
| Agricultural practices | `Season`, `pesticide_per_hectare` | Partly (no irrigation, seed or sowing data) |

No values were invented for missing factors, and no unrelated weather or soil
dataset was joined on crop name. A short search found that the only public
dataset covering all factors (Kaggle "Agriculture Crop Yield", 1,000,000 rows)
has no documented observational source and even contains negative yields, so
it appears synthetic and was not used.

## Cleaning rules (implemented in `data_utils.clean_data`)

| # | Rule | Rows removed | Rows left |
|---|---|---|---|
| 1 | Trim and collapse spaces in Crop/Season/State labels | 0 | 19,689 |
| 2 | Convert numeric columns with `pd.to_numeric(errors="coerce")` (0 conversion failures) | 0 | 19,689 |
| 3 | Exact duplicate rows (0 found; 0 duplicate crop-year-season-state keys) | 0 | 19,689 |
| 4 | Missing values (0 found in the raw file) | 0 | 19,689 |
| 5 | Area <= 0 (none found) | 0 | 19,689 |
| 6 | Crops not in tonnes (Coconut 172, Cotton(lint) 476, Jute 181, Mesta 210, Sannhamp 160) and the aggregate "Oilseeds total" (29) | 1,228 | 18,461 |
| 7 | Zero yield or zero production. A whole state producing exactly 0 (e.g. Tamil Nadu maize 2005, 202,830 ha) is far more likely to be unreported than a real failure | 81 | 18,380 |
| 8 | Yield disagrees with Production / Area by more than 2x (e.g. Cashewnut, Tamil Nadu 2008: Yield 338.5 but Production/Area 0.52) | 231 | 18,149 |
| 9 | Yield more than 10x the crop's median (median taken from training years 1997-2015 only), e.g. Maize 989.9 t/ha, Potato 311 t/ha (Delhi), Bajra 17-74 t/ha (Chhattisgarh) | 63 | **18,086** |

Rules 8 and 9 only remove values that are inconsistent or physically impossible.
Genuinely high yields (e.g. Tamil Nadu sugarcane above 100 t/ha) are kept.

## Processed file

`data/processed/cleaned_crop_yield.csv` - 18,086 rows: the original 10 columns
(cleaned) plus `row_id`, `log_area`, `fertilizer_per_hectare` and
`pesticide_per_hectare`. It is produced by `python train.py` and is an adapted
version of the original data (CC BY-SA 4.0, changes as listed above).
Cleaned data: 49 crops, 30 states, 6 seasons, 1997-2020; yield from 0.0036 to
165 t/ha (median 1.00, mean 4.29, skewness 5.55).

## Known limitations

- State-level totals only; no farm-level variation.
- No temperature, humidity, soil, irrigation or seed variety data.
- Fertilizer and pesticide are national yearly averages multiplied by area.
- Annual rainfall is the whole year, not the crop season.
- 2020 is incomplete (37 rows, all from Uttarakhand).
- One crop ("Other Summer Pulses", 10 rows) appears only in 2016-2019, so the
  model never saw it during training.

## If you need to re-download

Download `crop_yield.csv` from the Kaggle URL above (Kaggle login required) or
from the Hugging Face mirror, and place it at `data/raw/crop_yield.csv`.
