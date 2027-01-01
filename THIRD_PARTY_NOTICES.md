# Third-party notices

The [Apache License 2.0](LICENSE) applies to original KineMetis material. Each dependency keeps its own license. This inventory describes the source checkout and the dashboard built from the [frontend lockfile](frontend/pnpm-lock.yaml).

## Dashboard

The build writes `DEPENDENCY_LICENSES.md` to `frontend/dist` with the license texts Vite finds for packages included in the bundle. Keep that report, the `reference` directory, [LICENSE](LICENSE), [NOTICE](NOTICE) and this file with the built dashboard.

| Direct dependency | License | Attribution |
| --- | --- | --- |
| [React](https://github.com/facebook/react) and React DOM | MIT | Meta Platforms, Inc. and affiliates |
| [Lucide React](https://github.com/lucide-icons/lucide) | ISC and MIT for Feather portions | Lucide Contributors and Cole Bemis |
| [Recharts](https://github.com/recharts/recharts) | MIT | recharts |
| [highlight.js](https://github.com/highlightjs/highlight.js) | BSD-3-Clause | Ivan Sagalaev |
| [react-markdown](https://github.com/remarkjs/react-markdown) | MIT | Espen Hovlandsdal |
| [Swagger UI](https://github.com/swagger-api/swagger-ui) | Apache-2.0 | Copyright 2020-2021 SmartBear Software Inc. |

Swagger UI is copied separately from the npm package `swagger-ui-dist`. Its original license, notice and bundled component notices ship in `reference/LICENSE`, `reference/NOTICE` and `reference/swagger-ui-bundle.js.LICENSE.txt`. The [project notice](NOTICE) also reproduces its upstream attribution.

## Python packages

The repository contains dependency declarations and installation instructions. The installer downloads packages separately. The following groups summarize the licenses declared for the [base environment](requirements.txt). Consult the installed distributions for full texts, exceptions and bundled components.

| License | Packages |
| --- | --- |
| MIT | mcp, attrs, httpx-sse, jsonschema, jsonschema-specifications, pydantic-settings, PyJWT, referencing, rpds-py |
| MIT-0 | cffi |
| Apache-2.0 OR BSD-3-Clause | cryptography |
| PSF | pywin32 (Windows) |
| MIT | annotated-doc, annotated-types, anyio, fastapi, h11, iniconfig, pluggy, pydantic, pydantic_core, pytest, ruff, typing-inspection |
| BSD-3-Clause | pycparser, sse-starlette, click, colorama, httpcore, httpx, idna, psutil, pypdf, python-dotenv, starlette, uvicorn |
| BSD-2-Clause | Pygments |
| Apache-2.0 | python-multipart, opentelemetry-api |
| Apache-2.0 OR BSD-2-Clause | packaging |
| PSF-2.0 | typing_extensions |
| MPL-2.0 | [certifi](https://github.com/certifi/python-certifi) and its Mozilla certificate bundle |

The [optional Windows training environment](configs/rl-windows-py312.txt) adds Gymnasium, Stable-Baselines3, PyTorch, NumPy and supporting libraries. The [project extras](pyproject.toml) also list optional tracking tools. PyTorch and NumPy distributions include components with multiple licenses. If redistributing a Python environment or container, preserve its installed license files and review the actual wheels, native libraries, base image and OS package notices for the target platform.

## External services and models

No provider credentials, model weights or third-party training datasets are distributed with this checkout. Review the applicable provider, model and dataset terms before using or redistributing them.
