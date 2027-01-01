# Resource estimate before approval

These are serial planning estimates for one local machine. **No benchmark or pilot timing has been measured.** One run means one independent task × arm × budget × repeat. One run can contain several inference calls.

| Work | Runs | Assumed calls per run | Planned tokens | Aggregate cap | Hours |
|---|---:|---:|---:|---:|---:|
| Phase 2, generic + supervisor | 144 | 1 | 208,800 | 589,824 | 0.56 |
| Phase 1, matched single | 48 | 5 | 840,000 | 1,572,864 | 1.90 |
| Matched self-review | 48 | 7 | 1,176,000 | 1,572,864 | 2.50 |
| Matched supervision | 48 | 7 | 1,176,000 | 1,572,864 | 2.50 |
| Natural single | 48 | 5 | 840,000 | 1,179,648 | 1.90 |
| Natural self-review | 48 | 8 | 1,344,000 | 1,966,080 | 2.80 |
| Natural supervision | 48 | 8 | 1,344,000 | 1,966,080 | 2.80 |
| **Scored workload** | **432** | **2,064 calls total** | **6,928,800** | **10,420,224** | **14.96** |
| Excluded pilots | 16 | 84 calls total | 285,800 | 425,984 | 0.62 |
| **Including pilots** | **448** | **2,148 calls total** | **7,214,600** | **10,846,208** | **15.58** |

**Resource-limited option.** Phase 2 first. Its four pilot reviews plus 144 scored reviews total 148 calls, 214,600 planned tokens, a 606,208-token ceiling and about 35 minutes (slow scenario 64 minutes). The two constant baselines are computed from labels, with zero inference or tool calls. They do not increase the sample size.

## Basis and reproducible arithmetic

- Read-only inspection of this checkout's usage ledger found 20 non-estimated Ollama `qwen3.5:4b` worker calls on a single prior task. They totalled 61,458 input and 11,672 output tokens over 450.13 seconds including two retries. Median duration 11.62 s, mean 22.51 s, range 1.89–76.99 s. The context varied between 8,192 and 24,576. This is weak calibration, with no comparable independent 4B supervisor sample. The previous scripted GridWorld timings omit live inference and are unsuitable here.
- Assume 3,000 input + 500 output per Phase 1 call at 22.5 s, plus 30 s per run for isolation, public operations and automated grading. Assume 1,200 input + 250 output at 12 s for each shorter Phase 2 review, plus 2 s overhead. No retry multiplier. Average counts are scenarios, including early stops, with fewer calls in the capped revision stage. They imply no accuracy or correction assumption.
- Let `b = 16 × 3 = 48` task-repeat blocks and `v = 24 × 2 × 3 = 144` reviews. Add 2 to b and 4 to v to include pilots. Per block expect `5+7+7+5+8+8 = 40` calls across six runs. Planned input equals `120000b + 1200v`. Planned output equals `20000b + 250v`. The scored split is 5,932,800 input and 996,000 output. Hard allocation equals `(3×32768 + 24576 + 2×40960)b + 4096v`. Central seconds equal `(40×22.5 + 6×30)b + 14v`.
- Fast and slow scenarios use 12–45 s per Phase 1 call and 6–24 s per Phase 2 call with unchanged overhead. The combined range is **9.12–27.44 h** scored or **9.50–28.57 h** with pilots. Run deadlines alone sum to 100.8 h scored at 20 minutes per implementation and 2 minutes per review. Deadlines exclude offline grading, human audits, setup, shutdown and incident resolution. They are safeguards, not a runtime forecast.
- Estimated local inference service fees **$0**. No hosted requests or rentals. At illustrative whole-system draw 150 W and USD 0.20/kWh, 15.58 h is about 2.34 kWh or **$0.47** electricity, excluding hardware, operator time and idle time. Replace with measured power and tariff where available. Machine occupancy is not GPU utilization. Separate measurements are required for accelerator hours.
- Allow separate human review time. For instance two blinded readers at 2 minutes each for 144 Phase 2 responses require 9.6 person-hours before disagreements. This excludes Phase 1 transcript audits and implementation work.
- After authorization, use excluded pilots to check actual counts, duration, cold starts, template accounting, isolated execution and response validity. Update this forecast before scored runs. If the slow scenario or approved ceiling is infeasible, pause after Phase 2 or before launch for a decision. Never reduce repeat count or silently switch model, host, tools or task mix.
