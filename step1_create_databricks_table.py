"""
================================================================================
PenFed × Salesforce Digital Lending — Party Profile Risk Pipeline
STEP 1: Create Databricks Delta Table + Seed Sample Data
================================================================================

PURPOSE:
    Creates the `loan_applications` Delta table in Databricks Developer Edition
    that will serve as the feature store for Party Profile Risk scoring.
    Seeds the table with realistic sample loan application records.

DATABRICKS SETUP (one-time):
    1. Go to https://accounts.azuredatabricks.net (Developer Edition)
    2. Create a SQL Warehouse (Serverless recommended for Developer Edition)
    3. Generate a Personal Access Token:
       Settings → Developer → Access Tokens → Generate New Token
    4. Copy your Server Hostname and HTTP Path from:
       SQL Warehouses → <your warehouse> → Connection Details

SCHEMA MAPS TO SALESFORCE:
    applicant_id        → Applicant.Id (linked to Person Account)
    credit_score        → PartyCreditProfile (bureau-pulled score)
    dti_ratio           → PartyExpense / PartyIncome (derived ratio)
    annual_income       → PartyIncome.IncomeType = ANNUAL
    loan_amount         → ApplicationFormProduct (requested amount)
    loan_purpose        → ApplicationFormProduct.LoanPurpose
    employment_status   → PersonEmployment.EmploymentStatus
    months_employed     → PersonEmployment (tenure in months)
    existing_accounts   → PartyCreditProfileFinancialAccount (count)
    delinquencies_24m   → PartyCreditProfileAlert (count, 24-month window)
    hard_inquiries_6m   → PartyCreditProfileInquiry (count, 6-month window)
    bankruptcy_flag     → PartyProfileRisk (binary flag)
    lien_count          → PartyFinancialAssetLien (count)

REFERENCES:
    Databricks Developer Edition: https://www.databricks.com/try-databricks
    Databricks SQL Connector:     https://docs.databricks.com/dev-tools/python-sql-connector.html
    Salesforce Data Model:        developer.salesforce.com/docs/platform/data-models/guide/digital-lending.html
    PenFed DME April 2023:        DM Global — Bureau Characteristics section

INSTALL:
    pip install databricks-sql-connector pandas faker
================================================================================
"""

import os
import logging
from datetime import datetime, timedelta
import random

import pandas as pd
from databricks import sql
from faker import Faker

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Databricks Connection Config ──────────────────────────────────────────────
# Set these as environment variables — never hardcode credentials
DATABRICKS_SERVER_HOSTNAME = os.environ["DATABRICKS_SERVER_HOSTNAME"]
# e.g. "adb-1234567890123456.7.azuredatabricks.net"

DATABRICKS_HTTP_PATH = os.environ["DATABRICKS_HTTP_PATH"]
# e.g. "/sql/1.0/warehouses/abcdef1234567890"

DATABRICKS_TOKEN = os.environ["DATABRICKS_TOKEN"]
# Personal Access Token from Databricks Settings → Developer → Access Tokens

# ── Table Config ──────────────────────────────────────────────────────────────
# In Databricks UI: My organization → workspace → catalog `workspace` → schema `crm`
CATALOG    = "workspace"             # Catalog as shown in your Databricks UI
SCHEMA     = "crm"                   # `crm` schema under the `workspace` catalog
TABLE      = "loan_applications"     # Feature store table
FULL_TABLE = f"{CATALOG}.{SCHEMA}.{TABLE}"
NUM_SAMPLE_RECORDS = 500             # Seed records for dev/testing


# ── DDL ───────────────────────────────────────────────────────────────────────
CREATE_SCHEMA_SQL = f"""
CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}
COMMENT 'PenFed Digital Lending — Feature Store for Party Profile Risk Scoring'
"""

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {FULL_TABLE} (
    -- ── Identity ──────────────────────────────────────────────────────────
    applicant_id          STRING     NOT NULL   COMMENT 'Maps to Salesforce Applicant.Id',
    application_id        STRING     NOT NULL   COMMENT 'Maps to Salesforce ApplicationFormProduct.Id',
    snapshot_date         DATE       NOT NULL   COMMENT 'Date features were captured',

    -- ── Credit Bureau Features (DM Global equivalent) ────────────────────
    credit_score          INT                   COMMENT 'Tri-bureau score (EFX/EXP/TU). Maps to PartyCreditProfile',
    credit_score_bureau   STRING                COMMENT 'Bureau used: EFX | EXP | TU',
    hard_inquiries_6m     INT                   COMMENT 'Hard pulls in last 6 months. PartyCreditProfileInquiry count',
    delinquencies_24m     INT                   COMMENT '30+ day delinquencies in 24 months. PartyCreditProfileAlert count',
    existing_accounts     INT                   COMMENT 'Open trade lines. PartyCreditProfileFinancialAccount count',
    oldest_account_months INT                   COMMENT 'Age of oldest account in months',
    revolving_utilization DOUBLE                COMMENT 'Revolving credit utilization ratio 0.0–1.0',

    -- ── Income & Expense Features (PartyIncome / PartyExpense) ───────────
    annual_income         DOUBLE                COMMENT 'Gross annual income. PartyIncome.IncomeType = ANNUAL',
    monthly_expenses      DOUBLE                COMMENT 'Total monthly obligations. PartyExpense',
    dti_ratio             DOUBLE                COMMENT 'Debt-to-income = monthly_expenses / (annual_income/12)',

    -- ── Employment (PersonEmployment) ─────────────────────────────────────
    employment_status     STRING                COMMENT 'EMPLOYED | SELF_EMPLOYED | RETIRED | UNEMPLOYED',
    months_employed       INT                   COMMENT 'Tenure at current employer in months',
    employer_industry     STRING                COMMENT 'Industry sector of employer',

    -- ── Application Features (ApplicationFormProduct) ─────────────────────
    loan_amount           DOUBLE                COMMENT 'Requested loan amount. ApplicationFormProduct',
    loan_purpose          STRING                COMMENT 'ApplicationFormProduct.LoanPurpose',
    loan_term_months      INT                   COMMENT 'Requested term. ApplicationFormTerm',
    product_type          STRING                COMMENT 'CREDIT_CARD | PERSONAL_LOAN | AUTO | DEPOSIT',
    ltv_ratio             DOUBLE                COMMENT 'Loan-to-value (Auto only). PartyFinancialAsset',

    -- ── Risk Flags (PartyProfileRisk / PartyFinancialAssetLien) ──────────
    bankruptcy_flag       BOOLEAN               COMMENT 'Prior bankruptcy on record. PartyProfileRisk',
    lien_count            INT                   COMMENT 'Active liens. PartyFinancialAssetLien count',
    fraud_score           DOUBLE                COMMENT 'CrossCore composite fraud score 0.0–1.0. PartyScreeningSummary',
    watchlist_flag        BOOLEAN               COMMENT 'AML/OFAC hit. PartyScreeningSummary',

    -- ── Target Label (for training) ───────────────────────────────────────
    default_flag          BOOLEAN               COMMENT 'Historical outcome: true = defaulted within 12 months',
    risk_band             STRING                COMMENT 'Derived: LOW | MEDIUM | HIGH | VERY_HIGH'
)
USING DELTA
PARTITIONED BY (product_type)
TBLPROPERTIES (
    'delta.autoOptimize.optimizeWrite' = 'true',
    'delta.autoOptimize.autoCompact'   = 'true'
)
COMMENT 'PenFed loan application feature store for Party Profile Risk scoring. \
Maps to Salesforce FSC Digital Lending objects per developer.salesforce.com data model.'
"""


# ── Sample Data Generator ─────────────────────────────────────────────────────
def generate_sample_records(n: int) -> pd.DataFrame:
    """
    Generate realistic synthetic loan application records for development.
    Feature distributions are calibrated to approximate real credit portfolio
    characteristics — NOT real PenFed data.
    """
    fake = Faker()
    random.seed(42)
    records = []

    product_types = ["CREDIT_CARD", "PERSONAL_LOAN", "AUTO", "DEPOSIT"]
    purposes = {
        "CREDIT_CARD":    ["EVERYDAY_PURCHASES", "BALANCE_TRANSFER", "REWARDS"],
        "PERSONAL_LOAN":  ["DEBT_CONSOLIDATION", "HOME_IMPROVEMENT", "MEDICAL", "OTHER"],
        "AUTO":           ["NEW_VEHICLE", "USED_VEHICLE", "REFINANCE"],
        "DEPOSIT":        ["SAVINGS", "CHECKING", "MONEY_MARKET"],
    }
    bureaus     = ["EFX", "EXP", "TU"]
    industries  = ["TECHNOLOGY", "HEALTHCARE", "FINANCE", "EDUCATION", "RETAIL",
                   "GOVERNMENT", "MANUFACTURING", "REAL_ESTATE"]
    emp_statuses = ["EMPLOYED", "SELF_EMPLOYED", "RETIRED", "UNEMPLOYED"]

    for _ in range(n):
        product  = random.choice(product_types)
        score    = random.randint(480, 850)

        # Income bands correlated with credit score
        if score >= 720:
            annual_income = random.uniform(75_000, 300_000)
        elif score >= 640:
            annual_income = random.uniform(40_000, 120_000)
        else:
            annual_income = random.uniform(20_000, 65_000)

        monthly_income   = annual_income / 12
        monthly_expenses = random.uniform(monthly_income * 0.15, monthly_income * 0.65)
        dti              = round(monthly_expenses / monthly_income, 4)

        loan_amount = {
            "CREDIT_CARD":   random.uniform(500,    25_000),
            "PERSONAL_LOAN": random.uniform(1_000,  50_000),
            "AUTO":          random.uniform(8_000,  75_000),
            "DEPOSIT":       random.uniform(500,    50_000),
        }[product]

        ltv = round(random.uniform(0.5, 1.2), 4) if product == "AUTO" else None

        # Default probability inversely correlated with credit score
        default_prob = max(0.01, (750 - score) / 700)
        defaulted    = random.random() < default_prob

        # Risk band from DTI + credit score
        if score >= 720 and dti < 0.35:
            band = "LOW"
        elif score >= 660 and dti < 0.45:
            band = "MEDIUM"
        elif score >= 580 and dti < 0.55:
            band = "HIGH"
        else:
            band = "VERY_HIGH"

        fraud_score  = round(random.uniform(0.0, 0.3) if not defaulted
                             else random.uniform(0.1, 0.9), 4)

        records.append({
            "applicant_id":          f"APL-{fake.uuid4()[:8].upper()}",
            "application_id":        f"APP-{fake.uuid4()[:8].upper()}",
            "snapshot_date":         (datetime.today()
                                      - timedelta(days=random.randint(0, 90))).date(),
            "credit_score":          score,
            "credit_score_bureau":   random.choice(bureaus),
            "hard_inquiries_6m":     random.randint(0, 8),
            "delinquencies_24m":     random.randint(0, 5),
            "existing_accounts":     random.randint(1, 20),
            "oldest_account_months": random.randint(6, 300),
            "revolving_utilization": round(random.uniform(0.0, 0.95), 4),
            "annual_income":         round(annual_income, 2),
            "monthly_expenses":      round(monthly_expenses, 2),
            "dti_ratio":             dti,
            "employment_status":     random.choice(emp_statuses),
            "months_employed":       random.randint(0, 240),
            "employer_industry":     random.choice(industries),
            "loan_amount":           round(loan_amount, 2),
            "loan_purpose":          random.choice(purposes[product]),
            "loan_term_months":      random.choice([12, 24, 36, 48, 60, 84]),
            "product_type":          product,
            "ltv_ratio":             ltv,
            "bankruptcy_flag":       random.random() < 0.05,
            "lien_count":            random.randint(0, 3),
            "fraud_score":           fraud_score,
            "watchlist_flag":        random.random() < 0.005,
            "default_flag":          defaulted,
            "risk_band":             band,
        })

    return pd.DataFrame(records)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("Connecting to Databricks: %s", DATABRICKS_SERVER_HOSTNAME)

    with sql.connect(
        server_hostname = DATABRICKS_SERVER_HOSTNAME,
        http_path       = DATABRICKS_HTTP_PATH,
        access_token    = DATABRICKS_TOKEN,
    ) as conn:
        with conn.cursor() as cursor:

            # 1. Create schema
            log.info("Creating schema: %s.%s", CATALOG, SCHEMA)
            cursor.execute(CREATE_SCHEMA_SQL)
            log.info("Schema ready.")

            # 2. Create Delta table
            log.info("Creating Delta table: %s", FULL_TABLE)
            cursor.execute(CREATE_TABLE_SQL)
            log.info("Table created (or already exists).")

            # 3. Seed sample data
            log.info("Generating %d sample records...", NUM_SAMPLE_RECORDS)
            df = generate_sample_records(NUM_SAMPLE_RECORDS)

            # Build batched INSERT VALUES — Databricks SQL connector
            # does not support pandas .to_sql() natively; use parameterised inserts
            cols = ", ".join(df.columns)
            placeholders = ", ".join(["?"] * len(df.columns))
            insert_sql = (
                f"INSERT INTO {FULL_TABLE} ({cols}) VALUES ({placeholders})"
            )

            batch_size = 100
            total_inserted = 0
            for start in range(0, len(df), batch_size):
                batch = df.iloc[start : start + batch_size]
                rows  = [
                    tuple(
                        None if (v is None or (isinstance(v, float)
                                               and pd.isna(v)))
                        else bool(v) if isinstance(v, bool)
                        else v
                        for v in row
                    )
                    for row in batch.itertuples(index=False, name=None)
                ]
                cursor.executemany(insert_sql, rows)
                total_inserted += len(rows)
                log.info("  Inserted batch: %d / %d records",
                         total_inserted, NUM_SAMPLE_RECORDS)

            # 4. Verify
            cursor.execute(f"SELECT COUNT(*) AS cnt FROM {FULL_TABLE}")
            count = cursor.fetchone()[0]
            log.info("Table verified. Total rows in %s: %d", FULL_TABLE, count)

            # 5. Preview
            cursor.execute(
                f"SELECT applicant_id, product_type, credit_score, dti_ratio, "
                f"risk_band FROM {FULL_TABLE} LIMIT 5"
            )
            rows = cursor.fetchall()
            log.info("Sample rows:")
            for row in rows:
                log.info("  %s", row)

    log.info("Step 1 complete. Table '%s' is ready for model training.", FULL_TABLE)
    log.info("Next: Run step2_train_and_score.py")


if __name__ == "__main__":
    main()
