# Releasing Ink2Text for macOS

Status: release automation, App Store Connect API-key notarization, and the
checksum-pinned model artifact pipeline are implemented and covered by local
tests. No signed/notarized release has been published from this repository
yet: a maintainer must provision credentials and a licence-reviewed model
archive, then run the release workflow. Ink2Text remains free, MIT-licensed,
and local-only at runtime.

## What a release contains

- `Ink2Text-<version>.zip` — `Ink2Text.app` signed with a Developer ID
  Application certificate and hardened runtime, notarized by Apple, stapled,
  and re-zipped. It bundles the compiled native Core ML model.
- `Ink2Text-<version>.zip.sha256` — SHA-256 checksum of the archive.
- Model weights, training datasets, `.mlpackage`, `.mlmodelc`, `.pth`, and
  `.onnx` files are never committed to git and are not part of the source
  archive. The workflow downloads a checksum-pinned model archive at build
  time and compiles it into the app bundle.

The release tag must be `v<version>` matching both
`apps/Ink2Text/Sources/Ink2TextCore/Models/Version.swift` and
`ink2text/version.py` (for example `v0.40.0`).

## One-time GitHub setup

The workflow definition is
[`.github/workflows/release.yml`](../.github/workflows/release.yml). It runs
on pushed `v*` tags or by manual `workflow_dispatch`, in the GitHub
environment named `release`. Configure required reviewers or tag protection
on that environment if you want an approval gate before signing.

### Required secrets

Store these as repository or `release` environment secrets:

| Secret | Required | Purpose |
| --- | --- | --- |
| `MACOS_CERTIFICATE_P12` | yes | Base64 of the Developer ID Application certificate and private key exported as `.p12`. |
| `MACOS_CERTIFICATE_PASSWORD` | yes | Password for that `.p12` export. |
| `APPSTORE_CONNECT_API_KEY` | yes | Raw contents of the App Store Connect API key `.p8` file (PEM text). |
| `APPSTORE_CONNECT_API_KEY_ID` | yes | App Store Connect API key ID (for example `ABC123DEFG`). |
| `APPSTORE_CONNECT_API_ISSUER_ID` | Team keys only | Issuer UUID. Required for Team API keys; leave unset for Individual API keys. |
| `INK2TEXT_MODEL_URL` | yes | URL of the model archive (`https://`, `file://`, or loopback `http://` only; `.zip` containing exactly one `.mlpackage` or `.mlmodelc`), normally private artifact storage. |
| `INK2TEXT_MODEL_SHA256` | yes | 64-character hex SHA-256 of the model archive. |
| `INK2TEXT_MODEL_TOKEN` | no | Bearer token for downloading a private model archive URL. |
| `KEYCHAIN_PASSWORD` | no | Password for the temporary signing keychain; generated randomly when unset. |

The preflight step fails clearly when a required secret is missing. GitHub
masks secret values in logs; the workflow writes temporary key files with
owner-only permissions and deletes them in an `if: always()` cleanup step.

### 1. Developer ID Application certificate

1. Create or locate a **Developer ID Application** certificate in the Apple
   Developer portal. An Apple Distribution certificate cannot sign a direct
   macOS download.
2. In Keychain Access, export the certificate **with its private key** as a
   password-protected `.p12`.
3. Base64-encode it and store the result in `MACOS_CERTIFICATE_P12`:

   ```bash
   base64 < DeveloperID.p12 | pbcopy
   ```

4. Store the `.p12` password in `MACOS_CERTIFICATE_PASSWORD` and delete the
   local `.p12` when finished. Never commit certificate material.

The workflow creates a temporary keychain, imports the `.p12`, selects the
first `Developer ID Application:` identity, and passes it to
`Packaging/package-app.sh` as `CODESIGN_IDENTITY`. The keychain is deleted at
the end of the job.

### 2. App Store Connect API key for notarization

1. In App Store Connect, open **Users and Access → Integrations → App Store
   Connect API** and create a key with access for notarization, following
   Apple's current role guidance.
2. Download the `.p8` file once (Apple does not let you download it again).
   Store its full PEM text in `APPSTORE_CONNECT_API_KEY` and its key ID in
   `APPSTORE_CONNECT_API_KEY_ID`.
3. For a **Team API key**, also store the issuer ID in
   `APPSTORE_CONNECT_API_ISSUER_ID`. For an **Individual API key**, leave the
   issuer secret unset; `notarytool` requires that an Individual key has no
   issuer.

The workflow writes the `.p8` to a temporary file and passes `--key`,
`--key-id`, and optionally `--issuer` to `notarytool` through
`package-app.sh`. The other supported local form is a keychain profile via
`NOTARY_PROFILE` (for example `xcrun notarytool store-credentials ink2text
--key AuthKey.p8 --key-id KEYID --issuer ISSUER`). Profile and API-key auth
are mutually exclusive; `package-app.sh` rejects a mixture. Either method
requires a Developer ID signing identity.

### 3. Model archive

Train locally, export a Core ML `.mlpackage`, and store the archive outside
git (for example private object storage or a private release):

```bash
python -m ink2text.inknet.train --epochs 8 --batch-size 256 --output inknet_byclass.pth
python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage
ditto -c -k --keepParent inknet_byclass.mlpackage inknet_byclass-model.zip
shasum -a 256 inknet_byclass-model.zip    # set as INK2TEXT_MODEL_SHA256
```

Set `INK2TEXT_MODEL_URL` (and `INK2TEXT_MODEL_TOKEN` if the URL needs bearer
auth) and `INK2TEXT_MODEL_SHA256`. At build time,
`apps/Ink2Text/Packaging/fetch-model.sh` accepts only `https://`, `file://`,
and loopback `http://` (`127.0.0.1`, `localhost`, or `[::1]`) URLs, rejects
non-loopback HTTP and other schemes, downloads the archive, verifies the
SHA-256 **before** extracting it, rejects archives unless they contain exactly
one `.mlpackage` or `.mlmodelc` with its required manifest or `coremldata.bin`,
and prints the model path for the packaging script. Temporary download/stage
directories are cleaned up on success and failure. The app itself never
downloads a model; recognition remains local-only.

The workflow can be checked locally without credentials:

```bash
apps/Ink2Text/Packaging/fetch-model.sh \
  --url "file:///path/to/inknet_byclass-model.zip" \
  --sha256 "<64-hex-digest>" \
  --output /tmp/ink2text-model-check
```

## Model asset provenance and licensing

This section is the release blocker that requires a maintainer decision before
publishing trained weights. Keep the code (`LICENSE`, MIT) and model assets
separate in release notes and records.

### EMNIST

- Training downloads **EMNIST ByClass** locally into `data/EMNIST/raw/` (not
  committed). It provides the 62 handwritten digit and letter classes.
- EMNIST is distributed by NIST under **CC BY-SA 4.0**. Attribution should
  cite the dataset and its paper (Cohen et al., "EMNIST: an extension of
  MNIST to handwritten letters", 2017) and link the
  [NIST EMNIST dataset page](https://www.nist.gov/itl/products-and-services/emnist-dataset).
- Because CC BY-SA 4.0 has attribution and share-alike terms, trained model
  weights that incorporate EMNIST data may be treated as derivatives. Record
  the licence review decision and any required notices before distributing
  model artifacts; do not assume the MIT code licence covers model weights.
  This document is not legal advice.
- Raw EMNIST IDX files are never added to git or attached to releases.

### Synthetic glyphs and local fonts

- `ink2text/inknet/synthetic.py` renders the 94 non-space printable ASCII
  classes offline from local font files selected at training time. Candidate
  paths include macOS system print and handwriting-style fonts (Arial,
  Helvetica, Helvetica Neue, Verdana, Georgia, Times New Roman, Courier New,
  Menlo, Monaco, Noteworthy, Marker Felt, Chalkboard/SE, Chalkduster, Bradley
  Hand, Comic Sans), Windows fonts, and open fonts such as DejaVu,
  Liberation, and GNU FreeFont when installed.
- Font files are not redistributed in git or in the release archive. Font
  licences differ (platform system fonts, Bitstream Vera/DejaVu terms, SIL
  Open Font License for Liberation, GPL-with-font-exception for GNU FreeFont,
  Microsoft font licences); rasterised glyph training data and resulting
  weights still need a licence check. Prefer clearly redistributable fonts if
  the review requires it.
- Record which font files/families were actually used for the checkpoint that
  produced a release model artifact.

### Model artifact provenance record

Before publishing a release, record (alongside the model artifact or in the
release pull request, never by committing weights):

- release tag/version and workflow run URL;
- model archive filename and SHA-256, plus the source checkpoint SHA-256
  (stored outside git);
- training command, seed, epochs, architecture, EMNIST split/counts, and
  synthetic glyph count;
- font paths/families and licence notes actually used;
- EMNIST CC BY-SA 4.0 attribution/share-alike review outcome and approver;
- local evaluation summary (from `python -m ink2text.evaluation` with private
  fixtures) with fixture text and personal samples omitted.

Keep `.pth`, `.pt`, `.onnx`, `.mlpackage`, `.mlmodelc`, `.mlmodel`, datasets,
and personal handwriting fixtures out of git; the release archive may bundle
only the compiled model needed by `Ink2Text.app`.

## Cutting a release

1. Merge the version bump to `main`; both version sources must agree.
2. Make sure the model archive checksum and licence review are current.
3. Either push a signed tag:

   ```bash
   git checkout main
   git pull --ff-only
   git tag -s v0.40.0 -m "Ink2Text - Beta 0.40"
   git push origin v0.40.0
   ```

   or run **Actions → Release → Run workflow** on `main`. Manual runs accept
   an optional `tag` input (default `v<version>`) and a `draft` input (default
   `true`) so you can inspect the draft before publishing. The tag must equal
   `v<Version.swift>`.

The workflow then:

1. resolves the tag and checks `Version.swift`/`version.py` parity;
2. validates required secrets and SHA-256 format;
3. downloads and verifies the model archive with `fetch-model.sh`;
4. imports the Developer ID certificate into a temporary keychain;
5. writes the App Store Connect `.p8` key and configures `notarytool` auth;
6. builds, packages, signs, submits for notarization, staples, re-zips, and
   self-checks the app through `make -C apps/Ink2Text package`;
7. unpacks the zip, verifies signature, stapler ticket, and Gatekeeper
   assessment, and writes the `.sha256` checksum;
8. creates the GitHub Release with the zip and checksum (draft when requested);
9. always deletes the temporary keychain, key files, model, and scratch data.

### Verifying a downloaded release

```bash
shasum -a 256 -c Ink2Text-0.40.0.zip.sha256
ditto -x -k Ink2Text-0.40.0.zip .
codesign --verify --deep --strict --verbose=2 Ink2Text.app
xcrun stapler validate Ink2Text.app
spctl --assess --type execute --verbose=2 Ink2Text.app
```

## Local checks and troubleshooting

- `python -m unittest discover -s tests -p 'test_release.py' -v` covers bash
  syntax, notary auth argument validation, URL scheme/cleanup checks, model
  download checksum/token/extraction handling, rendered bundle metadata/layout
  checks, workflow wiring, ignore rules, and required release documentation.
- CI assembles a layout-only bundle (`ALLOW_MISSING_MODEL=1`) and validates
  its signature; it does **not** hold signing/notary secrets and cannot
  exercise a real notarization. The first credentialed release run is the live
  verification.
- `Invalid checksum` / `SHA-256 mismatch` means the uploaded model archive
  changed; re-upload it and update `INK2TEXT_MODEL_SHA256`.
- `no Developer ID Application identity` means the `.p12` contains the wrong
  certificate type or no private key.
- Notarization errors from `notarytool` are usually a wrong key ID, a Team key
  without `APPSTORE_CONNECT_API_ISSUER_ID`, or an Individual key with an issuer
  set; check the `.p8` contents and key type.
- Rotate a leaked certificate by revoking it in the Apple Developer portal and
  replacing `MACOS_CERTIFICATE_P12`. Rotate API keys in App Store Connect and
  update the three App Store Connect secrets. Rotate a model URL token by
  updating `INK2TEXT_MODEL_TOKEN` and invalidating the old token at the
  storage provider.
