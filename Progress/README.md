# Project Milestones

This folder contains the project work, experiments, and demonstrations. Each milestone has its own README with its data, steps, and results.

| Milestone | What it covers | Main result or status |
| --- | --- | --- |
| 1. Dwell-time prototype | Tests whether low-frequency GPS pings can estimate time spent near a stop. | An early Route 021 experiment reported a 14.4% reduction in ETA error. This result is specific to that prototype. |
| 2. Segment features | Builds stop-to-stop links and groups departures into five-minute time bins. | Small Route 021 prototype. |
| 3. Larger feature sample | Applies the feature process to more dates and vehicles. | 118,386 traversal records reported by the milestone. |
| 4. Date-aware data preparation | Matches each tracking date with route geometry from that same date. | Prepared the all-years Curitiba compilation. |
| 5. Baseline model comparison | Compares simple rules, classical models, and an LSTM. | Uses one source row group and 4,000 trips. Its scores should not be compared directly with Milestones 6 or 7. |
| 6. Line 020 journey ETA | Passenger-facing ETA prototype for line `020`, itinerary `2702`. | On 2,216 held-out full trips, LightGBM MAE was 380.8 seconds; historical baseline MAE was 727.6 seconds. This is a historical test, not a live service. |
| 7. Full-network Curitiba ETA | Shared hop-time model for multiple Curitiba lines. | Scanned the full source, then trained on a representative sample: 1,867,759 train hops. Test MAE was 27.95 seconds over 499,173 held-out hops. |

## Important comparison note

The milestones use different dates, samples, targets, and evaluation methods. A lower score in one milestone does not automatically mean it is a better model than a score from another milestone. Compare methods only when they were evaluated on the same test records using the same metric.

## Where to find details

- [Milestone 1](1_Dwell%20Time%20MWE%20%26%20Prototype%20%E2%80%93%2001%20Oct%202026/README.md)
- [Milestone 2](2_Segment%20Travel%20Times%20%26%20Features%20%E2%80%93%20Oct%202026/README.md)
- [Milestone 3](3_Full%20Scale%20Features%20%26%20Preprocessing%20%E2%80%93%20Oct%202026/README.md)
- [Milestone 4](4_Complete%20Dataset%20Preparation/README.md)
- [Milestone 5](5_Baseline%20Travel%20Time%20Models/README.md)
- [Milestone 6](6_Line%20020%20Journey%20ETA%20Prototype/README.md)
- [Milestone 7](7_Full%20Network%20Curitiba%20ETA/README.md)
