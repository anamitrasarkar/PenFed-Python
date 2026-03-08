## PenFed × Salesforce Digital Lending — Party Profile Risk Pipeline

<span style="color:#2e86de">**Source**</span> → <span style="color:#27ae60">**Feature Store (Databricks)**</span> → <span style="color:#f39c12">**ML Scoring**</span> → <span style="color:#c0392b">**Salesforce CRM**</span>

This repo demonstrates an end‑to‑end risk‑scoring pipeline from synthetic loan applications in Databricks to risk attributes on Salesforce `Contact` records using modern OAuth 2.0 JWT bearer authentication.

---

## High‑Level Flow

- <span style="color:#27ae60">**Step 1 — Databricks table + seed data**</span>  
  Create `workspace.crm.loan_applications` as a Delta table and insert synthetic loan applications.

- <span style="color:#f39c12">**Step 2 — Train + score**</span>  
  Train XGBoost + LightGBM ensemble on that table and write `models/scored_applications.csv`.

- <span style="color:#c0392b">**Step 3 — Salesforce writeback**</span>  
  Use JWT bearer flow to upsert risk fields onto `Contact` via `Applicant_ID__c` external ID.

---

## Prerequisites

### Local environment

- **Python**: 3.9+ (use `python3` on macOS).
- **pip dependencies**:

```bash
python3 -m pip install -r requirements.txt
```

- **Environment variables** (stored in `.env` in this repo):
  - Databricks:
    - `DATABRICKS_SERVER_HOSTNAME`
    - `DATABRICKS_HTTP_PATH`
    - `DATABRICKS_TOKEN`
  - Salesforce OAuth (JWT bearer):
    - `SF_LOGIN_URL`
    - `SF_CLIENT_ID`
    - `SF_USERNAME`
    - `SF_PRIVATE_KEY_PATH`

Load them into your shell before running any steps:

```bash
cd /Users/anamitra.sarkar/Projects/Python/penfed
set -a && source .env && set +a
```

### Databricks workspace

In the Databricks SQL editor, you should see:

- **Catalog**: `workspace`
- **Schema**: `crm`

Step 1 will create the `loan_applications` table inside `workspace.crm`.

### Salesforce scratch org

- External client app configured with:
  - JWT bearer enabled, public cert uploaded.
  - `SF_CLIENT_ID` = Consumer Key.
  - `SF_USERNAME` = user mapped to that app and permission set.
- Customizations on **Contact**:
  - `Applicant_ID__c` (Text, External ID, ideally Unique) — cross‑reference key.
  - `RiskScore__c` (Number(16,6))
  - `RiskBand__c` (Picklist: `LOW`, `MEDIUM`, `HIGH`, `VERY_HIGH`)
  - `ModelVersion__c` (Text(100))
  - `ScoredAt__c` (Date/Time)

---

## Detailed Step‑by‑Step Flow

### 1. Create Databricks table + seed data (Step 1)

- **Script**: `step1_create_databricks_table.py`
- **Color**: <span style="color:#27ae60">green — feature store</span>

What it does:

1. Connects to Databricks using `DATABRICKS_SERVER_HOSTNAME`, `DATABRICKS_HTTP_PATH`, `DATABRICKS_TOKEN`.
2. Creates schema and table:
   - Catalog: `workspace`
   - Schema: `crm`
   - Table: `loan_applications`
   - Fully qualified: `workspace.crm.loan_applications`
3. Generates synthetic loan applications (`NUM_SAMPLE_RECORDS`, default 500) with:
   - `applicant_id`, `application_id`, `snapshot_date`
   - Credit bureau features, income/expense, employment, product attributes, flags.
4. Inserts records in batches of 100.
5. Verifies row count and logs a small preview.

Run:

```bash
python3 step1_create_databricks_table.py
```

You can verify in Databricks:

```sql
SELECT COUNT(*) FROM workspace.crm.loan_applications;
SELECT * FROM workspace.crm.loan_applications LIMIT 10;
```

### 2. Train & score model (Step 2)

- **Script**: `step2_train_and_score.py`
- **Color**: <span style="color:#f39c12">amber — ML scoring</span>

What it does:

1. Reads features from `workspace.crm.loan_applications` for the last 90 days.
2. Splits features into:
   - Numeric, categorical, binary, and target `default_flag`.
3. Preprocesses:
   - Fill nulls, encode categoricals, cast booleans, normalize `ltv_ratio`.
4. Trains:
   - XGBoost binary classifier.
   - LightGBM binary classifier.
   - Weighted ensemble: `0.55 * xgb + 0.45 * lgb`.
5. Evaluates:
   - AUC, classification report, top feature importances.
6. Scores **all** records and derives:
   - `risk_score` (0–1).
   - `risk_band` (`LOW`, `MEDIUM`, `HIGH`, `VERY_HIGH`) via thresholds.
7. Writes outputs:
   - Models + encoders in `./models/`.
   - Scored CSV: `./models/scored_applications.csv` with columns:
     - `applicant_id`, `application_id`, `product_type`
     - `risk_score`, `risk_band`, `model_version`, `scored_at`

Run:

```bash
python3 step2_train_and_score.py
```

Check the CSV:

```bash
head -n 10 models/scored_applications.csv
```

### 3. Upsert risk scores into Salesforce Contacts (Step 3)

- **Script**: `step3_update_salesforce.py`
- **Color**: <span style="color:#c0392b">red — CRM writeback</span>

What it does:

1. Loads `./models/scored_applications.csv`.
2. Authenticates to Salesforce via **JWT bearer flow**:
   - Builds RS256 JWT using `SF_CLIENT_ID`, `SF_USERNAME`, `SF_PRIVATE_KEY_PATH`, `SF_LOGIN_URL`.
   - Exchanges JWT for `access_token` and `instance_url`.
3. Verifies Contact object and required fields exist.
4. For each scored row:
   - Uses `applicant_id` as the logical key.
   - Upserts into `Contact` as follows:
     - If a Contact **exists** with `Applicant_ID__c = applicant_id`:
       - **Update only** risk fields:
         - `RiskScore__c`, `RiskBand__c`, `ModelVersion__c`, `ScoredAt__c`.
     - If **no Contact exists**:
       - **Create** a new Contact with:
         - `LastName = "Applicant <applicant_id>"`
         - `Applicant_ID__c = applicant_id`
         - Risk fields as above.
5. Processes records in batches (default 200) with a small delay to be gentle on API limits.
6. Logs summary and writes any failures to `./models/salesforce_write_errors.csv`.

Run:

```bash
python3 step3_update_salesforce.py
```

Verify in Salesforce (SOQL example):

```sql
SELECT Applicant_ID__c,
       RiskScore__c,
       RiskBand__c,
       ModelVersion__c,
       ScoredAt__c,
       FirstName,
       LastName
FROM Contact
WHERE Applicant_ID__c != NULL
LIMIT 20
```

---

## End‑to‑End Sequence Diagram

```mermaid
sequenceDiagram
    autonumber

    participant Dev as Developer Laptop
    participant DB as Databricks SQL Warehouse<br/>workspace.crm
    participant ML as ML Models<br/>(XGBoost + LightGBM)
    participant SF as Salesforce Org<br/>(Contacts + JWT App)

    %% Step 1: Create table + seed data
    Dev->>DB: Connect via databricks-sql-connector<br/>using DATABRICKS_* env vars
    Dev->>DB: CREATE SCHEMA IF NOT EXISTS workspace.crm
    Dev->>DB: CREATE TABLE IF NOT EXISTS workspace.crm.loan_applications (...)
    Dev->>DB: INSERT synthetic loan applications (batches of 100)
    DB-->>Dev: Row count + sample rows

    %% Step 2: Train + score
    Dev->>DB: SELECT features + default_flag<br/>FROM workspace.crm.loan_applications
    DB-->>Dev: Feature dataset
    Dev->>ML: Preprocess + split train/val
    ML-->>Dev: Trained XGBoost + LightGBM models
    Dev->>ML: Score all records → risk_score, risk_band
    ML-->>Dev: Scored DataFrame
    Dev->>Dev: Save models + encoders under ./models/
    Dev->>Dev: Save models/scored_applications.csv

    %% Step 3: Salesforce writeback
    Dev->>SF: Build + POST JWT bearer assertion<br/>to SF_LOGIN_URL/services/oauth2/token
    SF-->>Dev: access_token + instance_url
    Dev->>SF: Describe Contact fields (Applicant_ID__c, RiskScore__c, ...)
    loop For each batch of scored rows
        Dev->>SF: If Contact with Applicant_ID__c exists<br/>update risk fields only
        SF-->>Dev: 200 OK (updated)
        Dev->>SF: Else create new Contact with<br/>LastName + Applicant_ID__c + risk fields
        SF-->>Dev: 201 Created
    end
    SF-->>Dev: Summary of created/updated Contacts
```

---

## Typical Run Sequence

From your terminal in the project root:

```bash
cd /Users/anamitra.sarkar/Projects/Python/penfed

set -a && source .env && set +a

python3 step1_create_databricks_table.py
python3 step2_train_and_score.py
python3 step3_update_salesforce.py
```

After that, open Salesforce and query `Contact` to see risk scores and bands populated against your `Applicant_ID__c` values.

