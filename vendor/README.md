# vendor/

Third-party binaries required at runtime but not redistributable.

## Contents (not committed)

- `ThetaTerminalv3.jar` — Theta Data market-data gateway. Download fresh
  from `https://download-latest.thetadata.us` (v3). Requires Java 21+.
- `creds.txt` — two-line credentials file:
  ```
  email@example.com
  your_password
  ```

Both files are listed in `.gitignore`.

## Running the Theta Terminal

From the repo root:

```bash
cd vendor
java -jar ThetaTerminalv3.jar
```

Terminal listens on `http://127.0.0.1:25503`. Sanity check once it says
`CONNECTED`:

```bash
curl 'http://127.0.0.1:25503/v2/hist/stock/eod?root=SPY&start_date=20240102&end_date=20240102'
```

See `docs/GEX_SubSpec_v0.5.md` §6 for full runtime notes.
