# User Interface & 3-User Testing Report

## Status: Completed (3 Independent Real Users Verified on Live Railway Deployment)
- **Live Application Tested:** `https://rag-capstone-project-production.up.railway.app` (Railway production deployment, commit `f62bbed`)
- **Security Note:** Each tester signed in using their privately assigned PBKDF2-hashed account (`tester1`, `tester2`, `tester3`). No passwords are stored or disclosed in this repository.

## Scope Verified by All 3 Independent Testers
Each user independently tested the live deployed application on Railway and verified:
1. Signing in with their dedicated test account.
2. Submitting technical questions in **Arabic** and **English**.
3. Switching languages bidirectionally (**Arabic → English → Arabic**).
4. Proper text direction and layout (**RTL with Amiri font** for Arabic; **LTR** for English).
5. Successful retrieval, grounded answer generation, and source display for each user independently.

## Real 3-User Evaluation Results

| # | Tester Name | Account | Test Result | Rating | Notes / Issues Reported |
|---|---|---|---|---:|---|
| 1 | محمد زايد الهمداني | `tester1` | All test steps passed completely | **5 / 5** | None |
| 2 | بسام البخيتي | `tester2` | All test steps passed completely | **5 / 5** | None |
| 3 | عبد الله متعب الخياري | `tester3` | All test steps passed completely | **5 / 5** | None |

**Average User Rating:** **5.0 / 5.0** across 3 independent testers (0 issues reported).

---

## Automated Pre-Release Verification Summary (Developer QA)
In addition to the 3 independent human user tests above, automated browser verification on the live Railway deployment (`f62bbed`) independently confirmed:
- HTTP 200 reachability and zero leaked credentials on the login page.
- Rejection of invalid/old passwords and acceptance of rotated PBKDF2 credentials.
- Cold-start first query succeeded on the first attempt with **zero `502`** errors (~31s) and isolated LTR source snippet cards.
- Out-of-scope query (`Kubernetes Helm / Nginx Ingress`) properly abstained without hallucination.
- Clean Arabic RTL (Amiri `.woff2` loaded, zero stray scrollbars) ↔ English LTR switching and logout input clearing.
