"""
================================================================================
PenFed × Salesforce Digital Lending — Party Profile Risk Pipeline
STEP 3 (v2): Modern JWT Bearer Flow Auth → Update Contact Risk Fields
================================================================================

PURPOSE:
    Reads scored applications from Step 2 and writes risk_score + risk_band
    to risk fields on the Salesforce Contact object.

    Uses OAuth 2.0 JWT Bearer Token Flow — the correct modern approach for
    server-to-server integration. No password. No security token. Works with
    scratch orgs, sandboxes, and production.

WHY JWT BEARER FLOW (not username/password):
    ✅ Works with scratch orgs (no security token exists in scratch orgs)
    ✅ No user credential ever transmitted
    ✅ Certificate-based — cryptographic proof of identity
    ✅ Standard for CI/CD, automated pipelines, server-to-server
    ✅ Recommended by Salesforce for all non-interactive integrations
    ❌ Username + Password + Security Token → legacy SOAP-era, discouraged,
       not supported in scratch orgs, vulnerable to MitM

HOW JWT BEARER FLOW WORKS:
    1. You generate an RSA key pair locally (private key stays on laptop)
    2. You upload the public certificate to Salesforce External Client App
    3. At runtime Python signs a JWT with your private key
    4. Python POSTs the signed JWT to Salesforce token endpoint
    5. Salesforce verifies the signature using the uploaded public cert
    6. Salesforce returns a short-lived access token
    7. Python uses that token for all subsequent REST API calls

ONE-TIME SETUP — run these terminal commands once:

    # 1. Generate RSA private key
    mkdir -p certs
    openssl genrsa -out certs/private.key 2048

    # 2. Generate self-signed public certificate (1 year)
    openssl req -new -x509 -key certs/private.key -out certs/public.crt -days 365 \
        -subj "/CN=PenFed Risk Pipeline"

    # 3. In Salesforce Setup → External Client Apps → New External Client App:
    #    - App Name:  PenFed Risk Scoring Pipeline
    #    - OAuth:     Enable OAuth Settings ✅
    #    - Scopes:    api, refresh_token
    #    - Digital:   Use Digital Signatures ✅ → Upload certs/public.crt
    #    - Save → Copy Consumer Key → set as SF_CLIENT_ID in .env
    #    - Policies → Permitted Users → "Admin approved users are pre-authorized"
    #    - Policies → Permission Sets → add your user's permission set

    # 4. For scratch orgs — authorize via SF CLI first (one-time):
    #    sf org login jwt \
    #        --username your@scratch.org \
    #        --jwt-key-file certs/private.key \
    #        --client-id <consumer_key> \
    #        --instance-url https://test.salesforce.com \
    #        --alias my-scratch

ENVIRONMENT VARIABLES (.env):
    SF_LOGIN_URL            https://test.salesforce.com   (scratch/sandbox)
                            https://login.salesforce.com  (production)
    SF_CLIENT_ID            Consumer Key from External Client App
    SF_USERNAME             Salesforce username e.g. user@penfed.org.scratch
    SF_PRIVATE_KEY_PATH     ./certs/private.key

REFERENCES:
    JWT Bearer Flow (Salesforce DX Developer Guide):
        https://developer.salesforce.com/docs/atlas.en-us.sfdx_dev.meta/sfdx_dev/sfdx_dev_auth_jwt_flow.htm
    External Client Apps:
        https://help.salesforce.com/s/articleView?id=sf.connected_app_overview.htm
    OAuth 2.0 flows guide (2025):
        https://blog.beyondthecloud.dev/blog/salesforce-oauth-2-0-flows-integrate-in-the-right-way
    PartyProfileRisk data model:
        developer.salesforce.com/docs/platform/data-models/guide/digital-lending.html
    sf org login jwt CLI reference:
        https://github.com/salesforcecli/plugin-auth

INSTALL:
    pip install simple-salesforce pandas requests cryptography python-dotenv
================================================================================
"""

import os
import time
import json
import base64
import logging
from pathlib import Path

import pandas as pd
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.backends import default_backend
from simple_salesforce import Salesforce
from simple_salesforce.exceptions import (
    SalesforceAuthenticationFailed,
    SalesforceMalformedRequest,
    SalesforceResourceNotFound,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
SF_LOGIN_URL        = os.environ.get("SF_LOGIN_URL", "https://test.salesforce.com")
SF_CLIENT_ID        = os.environ["SF_CLIENT_ID"]
SF_USERNAME         = os.environ["SF_USERNAME"]
SF_PRIVATE_KEY_PATH = os.environ.get("SF_PRIVATE_KEY_PATH", "./certs/private.key")

# Target object + fields in Salesforce
PARTY_RISK_OBJECT   = "Contact"
EXTERNAL_ID_FIELD   = "Applicant_ID__c"
FIELD_MAP = {
    "risk_score":    "RiskScore__c",
    "risk_band":     "RiskBand__c",
    "model_version": "ModelVersion__c",
    "scored_at":     "ScoredAt__c",
}

SCORED_CSV      = "./models/scored_applications.csv"
BATCH_SIZE      = 200
REQUEST_DELAY   = 0.05
SF_API_VERSION  = "59.0"


# ══════════════════════════════════════════════════════════════════════════════
# JWT BEARER FLOW AUTHENTICATION
# ══════════════════════════════════════════════════════════════════════════════

def _b64url(data: bytes) -> str:
    """Base64URL encode without padding — required by JWT spec (RFC 7519)."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _build_jwt(client_id: str, username: str, audience: str,
               private_key_path: str, expiry_secs: int = 300) -> str:
    """
    Build a signed RS256 JWT assertion.

    JWT Payload fields (Salesforce required):
        iss  → External Client App Consumer Key
        sub  → Salesforce username
        aud  → Login URL (https://login.salesforce.com or test.salesforce.com)
        exp  → Unix timestamp, max 5 minutes from now

    Reference:
        https://developer.salesforce.com/docs/atlas.en-us.sfdx_dev.meta/
        sfdx_dev/sfdx_dev_auth_jwt_flow.htm
    """
    header  = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"},
                                  separators=(",", ":")).encode())
    payload = _b64url(json.dumps({
        "iss": client_id,
        "sub": username,
        "aud": audience,
        "exp": int(time.time()) + expiry_secs,
    }, separators=(",", ":")).encode())

    signing_input = f"{header}.{payload}".encode("ascii")

    key_path = Path(private_key_path)
    if not key_path.exists():
        raise FileNotFoundError(
            f"Private key not found: {private_key_path}\n"
            "Generate it with:\n"
            "  openssl genrsa -out certs/private.key 2048\n"
            "  openssl req -new -x509 -key certs/private.key "
            "-out certs/public.crt -days 365 -subj '/CN=PenFed Risk Pipeline'"
        )

    with open(key_path, "rb") as f:
        private_key = serialization.load_pem_private_key(
            f.read(), password=None, backend=default_backend()
        )

    sig = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{header}.{payload}.{_b64url(sig)}"


def authenticate_jwt_bearer() -> tuple[str, str]:
    """
    Exchange a signed JWT for a Salesforce access token.

    Returns: (access_token, instance_url)

    This is the current Salesforce-recommended approach for all server-to-server
    and non-interactive integrations, including scratch orgs and CI/CD pipelines.
    No password. No security token. No browser.

    Reference:
        https://blog.beyondthecloud.dev/blog/salesforce-oauth-2-0-flows-integrate-in-the-right-way
    """
    log.info("Authenticating via OAuth 2.0 JWT Bearer Flow")
    log.info("  URL:      %s", SF_LOGIN_URL)
    log.info("  Username: %s", SF_USERNAME)
    log.info("  Key:      %s", SF_PRIVATE_KEY_PATH)

    assertion = _build_jwt(
        client_id        = SF_CLIENT_ID,
        username         = SF_USERNAME,
        audience         = SF_LOGIN_URL,
        private_key_path = SF_PRIVATE_KEY_PATH,
    )

    resp = requests.post(
        f"{SF_LOGIN_URL}/services/oauth2/token",
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion":  assertion,
        },
        timeout=30,
    )

    body = resp.json() if resp.content else {}

    if resp.status_code != 200:
        code = body.get("error", "unknown")
        desc = body.get("error_description", resp.text)

        # Surface actionable guidance for common JWT errors
        hints = {
            "invalid_grant": (
                "Common causes:\n"
                "  1. User not pre-authorized on External Client App\n"
                "     → Setup → External Client Apps → Policies\n"
                "       → Add your Profile or Permission Set\n"
                "  2. Public certificate not uploaded to External Client App\n"
                "     → Use Digital Signatures ✅ → Upload certs/public.crt\n"
                "  3. Audience mismatch — SF_LOGIN_URL must match exactly\n"
                "     (https://test.salesforce.com vs https://login.salesforce.com)\n"
                "  4. Clock skew > 5 minutes — check system time"
            ),
            "app_not_found": (
                "External Client App not deployed to this org.\n"
                "For scratch orgs: include the External Client App metadata\n"
                "in your source and deploy before running this script."
            ),
        }
        hint = hints.get(code, "")
        raise SalesforceAuthenticationFailed(code, f"{desc}\n\n{hint}".strip())

    log.info("Authenticated. Instance: %s", body["instance_url"])
    return body["access_token"], body["instance_url"]


def get_sf_session(access_token: str, instance_url: str) -> Salesforce:
    return Salesforce(
        instance_url = instance_url,
        session_id   = access_token,
        version      = SF_API_VERSION,
    )


# ══════════════════════════════════════════════════════════════════════════════
# OBJECT OPERATIONS
# ══════════════════════════════════════════════════════════════════════════════

def verify_access(sf: Salesforce) -> None:
    """Confirm Contact object + field access before processing records."""
    try:
        desc   = sf.__getattr__(PARTY_RISK_OBJECT).describe()
        fields = {f["name"] for f in desc.get("fields", [])}
        needed = set(FIELD_MAP.values()) | {EXTERNAL_ID_FIELD}
        missing = needed - fields
        if missing:
            log.warning(
            "Missing fields on %s: %s\n"
            "  Create them in Setup → Object Manager → %s → Fields\n"
            "  Ensure Contact has Applicant_ID__c (External ID) and risk fields.",
                PARTY_RISK_OBJECT, missing, PARTY_RISK_OBJECT,
            )
        else:
            log.info("All required fields confirmed on %s.", PARTY_RISK_OBJECT)
    except Exception as e:
        raise RuntimeError(
            f"Cannot describe {PARTY_RISK_OBJECT}. "
            f"Check API access and field-level security.\n{e}"
        )


def upsert_record(sf: Salesforce, applicant_id: str, payload: dict) -> int:
    """
    Upsert on External ID with Contact-specific required fields.

    Behaviour:
        - If a Contact with Applicant_ID__c == applicant_id exists:
              → UPDATE that record with the payload only (no LastName overwrite).
        - If not:
              → CREATE a new Contact with:
                    LastName = f"Applicant {applicant_id}"
                    Applicant_ID__c = applicant_id
                    plus the payload fields.

    Returns a pseudo-status code for consistency with existing logging:
        200 → existing record updated
        201 → new record created
    """
    obj = sf.__getattr__(PARTY_RISK_OBJECT)

    try:
        # Try to find an existing Contact by external ID
        existing = obj.get_by_custom_id(EXTERNAL_ID_FIELD, applicant_id)
        contact_id = existing.get("Id")
        if not contact_id:
            raise SalesforceResourceNotFound(
                f"Contact with {EXTERNAL_ID_FIELD}={applicant_id} missing Id"
            )

        obj.update(contact_id, payload)
        return 200

    except SalesforceResourceNotFound:
        # No existing Contact — create a new one and satisfy required LastName
        create_payload = {
            "LastName": f"Applicant {applicant_id}",
            EXTERNAL_ID_FIELD: applicant_id,
            **payload,
        }
        obj.create(create_payload)
        return 201


def process_batch(sf: Salesforce, batch_df: pd.DataFrame) -> dict:
    result = {"success": 0, "created": 0, "updated": 0, "error": 0, "errors": []}

    for _, row in batch_df.iterrows():
        aid = str(row["applicant_id"])
        try:
            payload = {
                FIELD_MAP["risk_score"]:    float(round(row["risk_score"], 6)),
                FIELD_MAP["risk_band"]:     str(row["risk_band"]),
                FIELD_MAP["model_version"]: str(row["model_version"]),
                FIELD_MAP["scored_at"]:     str(row["scored_at"]),
            }
            status = upsert_record(sf, aid, payload)
            result["success"] += 1
            result["created" if status == 201 else "updated"] += 1

        except (SalesforceMalformedRequest, SalesforceResourceNotFound, Exception) as e:
            log.error("Error for applicant %s: %s", aid, e)
            result["error"] += 1
            result["errors"].append({"applicant_id": aid, "error": str(e)})

        time.sleep(REQUEST_DELAY)

    return result


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # 1. Load scored records
    log.info("Loading: %s", SCORED_CSV)
    df = pd.read_csv(SCORED_CSV)
    if df.empty:
        log.warning("No records. Run step2_train_and_score.py first.")
        return
    log.info("Records to upsert into Salesforce: %d", len(df))

    # 2. Authenticate — JWT Bearer (modern, no security token)
    access_token, instance_url = authenticate_jwt_bearer()
    sf = get_sf_session(access_token, instance_url)

    # 3. Pre-flight: confirm object + field access
    verify_access(sf)

    # 4. Batch upsert
    batches = [df.iloc[i:i + BATCH_SIZE] for i in range(0, len(df), BATCH_SIZE)]
    log.info("Batches: %d × up to %d records", len(batches), BATCH_SIZE)

    totals = {"success": 0, "created": 0, "updated": 0, "error": 0, "errors": []}
    for n, batch in enumerate(batches, 1):
        log.info("Batch %d/%d (%d records)...", n, len(batches), len(batch))
        r = process_batch(sf, batch)
        for k in ("success", "created", "updated", "error"):
            totals[k] += r[k]
        totals["errors"].extend(r["errors"])
        log.info(
            "  ✅ %d (created: %d | updated: %d) | ❌ %d",
            r["success"], r["created"], r["updated"], r["error"],
        )

    if totals["errors"]:
        err_path = "./models/salesforce_write_errors.csv"
        pd.DataFrame(totals["errors"]).to_csv(err_path, index=False)
        log.warning("Errors saved: %s", err_path)

    log.info("=" * 60)
    log.info("Contact Risk Fields Update Complete")
    log.info("  Auth:      OAuth 2.0 JWT Bearer (no password / no security token)")
    log.info("  Total:     %d | ✅ %d (new: %d / updated: %d) | ❌ %d",
             len(df), totals["success"], totals["created"],
             totals["updated"], totals["error"])
    log.info("  Org:       %s", instance_url)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
