"""
================================================================================
PenFed × Salesforce Digital Lending — Party Profile Risk Pipeline
ORCHESTRATOR — Run all 3 steps in sequence
================================================================================
Usage:
    python run_pipeline.py
================================================================================
"""

import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def run_step(step_name: str, step_fn):
    log.info("=" * 60)
    log.info("STARTING: %s", step_name)
    log.info("=" * 60)
    start = time.time()
    try:
        result = step_fn()
        elapsed = time.time() - start
        log.info("COMPLETED: %s (%.1fs)", step_name, elapsed)
        return result
    except Exception as e:
        log.error("FAILED: %s — %s", step_name, e)
        sys.exit(1)


def main():
    log.info("PenFed × Salesforce Digital Lending — Party Profile Risk Pipeline")
    log.info("Option 1: Laptop → Databricks → XGBoost/LightGBM → Salesforce")

    # Step 1
    from step1_create_databricks_table import main as step1
    run_step("Step 1: Create Databricks Delta Table + Seed Data", step1)

    # Step 2
    from step2_train_and_score import main as step2
    run_step("Step 2: Train XGBoost/LightGBM + Score Applications", step2)

    # Step 3
    from step3_update_salesforce import main as step3
    run_step("Step 3: Update Salesforce PartyProfileRisk via External Client App", step3)

    log.info("=" * 60)
    log.info("✅ PIPELINE COMPLETE — All 3 steps finished successfully.")
    log.info("   Databricks → Model → Salesforce PartyProfileRisk")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
