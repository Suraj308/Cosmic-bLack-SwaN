"""Create Google Drive OAuth user credentials for the optional Kaggle checkpoint path.

Create a Google Cloud OAuth Desktop client first, enable the Google Drive API, and
keep both files outside this repository. The resulting token JSON is a secret.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-secrets", type=Path, required=True, help="Google OAuth Desktop client JSON")
    parser.add_argument("--output", type=Path, required=True, help="Private path for the token JSON; keep it out of Git")
    args = parser.parse_args()

    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise SystemExit("Install OAuth helper with: python -m pip install google-auth-oauthlib") from exc

    flow = InstalledAppFlow.from_client_secrets_file(
        str(args.client_secrets.expanduser().resolve()),
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )
    credentials = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(credentials.to_json(), encoding="utf-8")
    print(f"OAuth token saved to: {output}")
    print("Treat this file like a password. Do not upload it to Kaggle as a dataset or commit it to Git.")


if __name__ == "__main__":
    main()
