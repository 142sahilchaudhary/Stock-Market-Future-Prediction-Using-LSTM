# Power BI Integration Guide — StockPrediction

This guide explains how to connect **StockPrediction** Excel (`.xlsx`) and CSV exports to **Microsoft Power BI Desktop** to build interactive executive dashboards.

> **Transparency Note:** StockPrediction exports clean, structured, Power BI-ready datasets. It does **not** automatically publish or embed dashboards inside Power BI Service unless you import and publish them using your own Power BI Desktop/Service account.

---

## 1. Export Clean Datasets from StockPrediction

1. Sign in to **StockPrediction**.
2. Go to **Reports** (or **Stock Analysis** / **Stock Comparison**).
3. Select your stock ticker(s) and date range (e.g., `1y`, `2y`, `5y`, or custom `Start Date` / `End Date`).
4. Click **Export Excel (.xlsx)** or **Export CSV (.csv)**:
   - Single-stock `.xlsx` contains 6 pre-formatted sheets:
     - `Historical Data` (OHLCV + Ticker + Currency)
     - `Daily Returns` (Daily Return %, Cumulative Return %, Rolling Annualized Volatility %)
     - `Monthly Analysis` (Month, Closing Price, Monthly Return %)
     - `Performance Metrics` (Executive KPIs + data-quality audit counts)
     - `Stock Comparison` (Populated in multi-stock comparison workbooks)
     - `Model Evaluation` (LSTM MAE, RMSE, MAPE, R², Directional Accuracy vs. Naive Baseline)
   - Multi-stock comparison `.xlsx` contains:
     - `Comparison Summary`
     - `Stock Comparison` (Aligned inner-join date series with normalized base-100 prices)
     - `Model Evaluation`

---

## 2. Import CSV / XLSX into Power BI Desktop

1. Open **Power BI Desktop**.
2. Select **Home → Get Data → Excel workbook** (or **Text/CSV**).
3. Select the downloaded `.xlsx` file.
4. In the Navigator, select the sheets you need (`Historical Data`, `Daily Returns`, `Monthly Analysis`, `Performance Metrics`, `Model Evaluation`) and click **Transform Data**.
5. In **Power Query Editor**:
   - Remove the top 2 metadata rows (`Home → Remove Rows → Remove Top Rows → 2`).
   - Click **Use First Row as Headers**.
   - Confirm data types: `Date` as **Date**, prices/returns/volatility as **Decimal Number**, `Volume` as **Whole Number**, `Ticker` as **Text**.
   - Click **Close & Apply**.

---

## 3. Create a Date Table (Star Schema)

Go to **Modeling → New Table** and enter:

```dax
DateTable =
ADDCOLUMNS (
    CALENDAR ( MIN ( 'Historical Data'[Date] ), MAX ( 'Historical Data'[Date] ) ),
    "Year", YEAR ( [Date] ),
    "Quarter", "Q" & FORMAT ( [Date], "Q" ),
    "Month", FORMAT ( [Date], "MMM YYYY" ),
    "MonthNumber", MONTH ( [Date] ),
    "YearMonth", FORMAT ( [Date], "YYYY-MM" ),
    "Weekday", FORMAT ( [Date], "ddd" )
)
```

Right-click `DateTable` → **Mark as date table** → choose `[Date]`.

---

## 4. Establish Relationships

In **Model View**, connect:

- `DateTable[Date]` **1 → \*** `'Historical Data'[Date]`
- `DateTable[Date]` **1 → \*** `'Daily Returns'[Date]`
- `DateTable[Date]` **1 → \*** `'Monthly Analysis'[Month End Date]`

If importing multiple tickers into a single combined fact table, also add a **StockDimension** table (`Ticker`, `Company`, `Currency`) with **1 → \*** relationships on `[Ticker]`.

---

## 5. Essential DAX Measures

Create a new blank table called `_Measures` and add these formulas:

```dax
-- Total Return %
Total Return % =
VAR MinDate = MIN ( 'Historical Data'[Date] )
VAR MaxDate = MAX ( 'Historical Data'[Date] )
VAR StartPrice = CALCULATE ( AVERAGE ( 'Historical Data'[Close] ), 'Historical Data'[Date] = MinDate )
VAR EndPrice = CALCULATE ( AVERAGE ( 'Historical Data'[Close] ), 'Historical Data'[Date] = MaxDate )
RETURN
    DIVIDE ( EndPrice - StartPrice, StartPrice, 0 ) * 100

-- Average Closing Price
Average Closing Price = AVERAGE ( 'Historical Data'[Close] )

-- Maximum Closing Price
Maximum Closing Price = MAX ( 'Historical Data'[Close] )

-- Minimum Closing Price
Minimum Closing Price = MIN ( 'Historical Data'[Close] )

-- Average Volume
Average Volume = AVERAGE ( 'Historical Data'[Volume] )

-- Monthly Return %
Monthly Return % = AVERAGE ( 'Monthly Analysis'[Monthly Return %] )

-- Annualized Volatility
Annualized Volatility =
STDEV.S ( 'Daily Returns'[Daily Return %] ) * SQRT ( 252 )
```

*(Note: Verify column names match the exact headers loaded into your Power BI model.)*

---

## 6. Recommended Visualizations & Layout

| Dashboard Zone | Visual Type | Fields |
| --- | --- | --- |
| **Top Bar (Slicers)** | Slicer (Dropdown / Between) | `Ticker`, `DateTable[Date]` |
| **KPI Row** | Card visuals (5 cards) | `Total Return %`, `Average Closing Price`, `Maximum Closing Price`, `Minimum Closing Price`, `Annualized Volatility` |
| **Main Left (60%)** | Line Chart | X: `DateTable[Date]`, Y: `Historical Data[Close]`, Legend: `Ticker` |
| **Main Right (40%)** | Bar / Column Chart | X: `Monthly Analysis[Month]`, Y: `Monthly Return %` (conditional color green/red) |
| **Bottom Left** | Area Chart | X: `DateTable[Date]`, Y: `Daily Returns[Cumulative Return %]` |
| **Bottom Center** | Line Chart | X: `DateTable[Date]`, Y: `Daily Returns[Rolling Annualized Volatility %]` |
| **Bottom Right** | Clustered Column Chart | X: `DateTable[Date]`, Y: `Average Volume` |

### Stock Comparison Page
1. Import the multi-stock `.xlsx` (`Comparison Summary` and `Stock Comparison` sheets).
2. Plot `*_normalized` columns on a **Line Chart** (`Base = 100`) so differently priced stocks (e.g., `RELIANCE.NS` vs `TCS.NS`) compare fairly.
3. Add a **Table** visual from `Comparison Summary` showing Cumulative Return %, Annualized Volatility %, Best/Worst Day %, and Average Volume.

### LSTM Evaluation Page
1. Import the `Model Evaluation` sheet.
2. Show a **Table** comparing `MAE`, `RMSE`, `MAPE %`, `R2 Score`, and `Directional Accuracy %` against `Naive Baseline MAE` and `Naive Baseline R2`.
3. Add a disclaimer banner noting that forecasts are statistical estimates, not financial advice.
