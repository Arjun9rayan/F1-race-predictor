# F1 Race Predictor

An end-to-end Machine Learning and Deep Learning system to forecast finishing positions in Formula 1 Grand Prix races.

## ⚙️ Installation & Setup

Clone the repository and install the dependencies:
```bash
git clone git@github.com:Archit-P-Singh/F1-Race-Predictor.git
cd F1-Race-Predictor
pip install -r requirements.txt
```

## 📂 Folder Structure

*   `Data_Collection/`: FastF1 API data extractors and raw databases.
*   `Data_Preprocessing/`: Macro aggregation scripts and train/test splits.
*   `Models/`: Core ML models (CatBoost, TFT, and Fusion logic).

## 🔄 Data Collection

The collection script `Data_Collection/dataset_get.py` pulls lap times, weather metrics, tyre compounds, and flag status logs. Caching is stored in `f1_cache/` to avoid network bottlenecks.

## 🗃️ Data Preprocessing

Lap-by-lap details are summarized to race levels using `Data_Preprocessing/aggregate_laps_to_race.py`. Key statistics compiled include mean/std/min lap times, dominant compounds, and average weather conditions.

## 🌲 CatBoost Regressor Model

The Gradient Boosting architecture (`Models/catboost_model/`) incorporates engineered features like previous GP finishing ranks, grid shifts, and rolling performance window indices (3 and 5 history cycles).

## 🧠 Temporal Fusion Transformer (TFT)

An attention-based deep network (`Models/tft_model/`) designed for multi-horizon forecasting, grouping sequences by Driver, using dynamic time steps (`time_idx`), and tracking dynamic weather and pace trends.

## 🎛️ Fusion & Ensembling

Our fusion architecture combines base predictors linearly to balance instantaneous form with historical depth:
$$\text{Final Pred} = w \cdot \text{CatBoost} + (1 - w) \cdot \text{TFT}$$
Weights are searched inside `Models/fusion_model/` and saved to `fusion_weights.json`.

## 🏁 Prediction Orchestration

To predict finishing arrays for future or historical GP runs, execute:
```bash
python predict_next_race.py <season> <round> --race_name <GP Name> --grid_file <grid.csv>
```

## 📈 Season Evaluation

The validation script `evaluate_season_2025.py` runs batch simulations chronologically for the 2025 F1 Season (Rounds 13 to 23), producing detailed comparison CSV results.

## 📐 Metrics & Evaluations

We utilize RMSE, nDCG@k, and Precision/Recall@k metrics. Due to uniform top-$k$ comparisons, Precision and Recall metrics converge to identical values mathematically.

## 📜 License

This project is licensed under the MIT License - feel free to fork and enhance!
