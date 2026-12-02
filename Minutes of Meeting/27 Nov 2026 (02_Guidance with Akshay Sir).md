# Minutes of Meeting: Bus ETA Prediction Model and Graph Neural Network Architecture with Akshay

**Meeting date:** 27 November 2026

**Purpose:** Review the Curitiba bus dataset, progress on ETA prediction, the proposed graph-based architecture, and a practical path to a working prototype.

> **Where to find the detailed plan:** The mentor’s **`INTERN 15 DAY PROTOTYPE PLAN.md`** is present in the **Progress folder**. It contains the full day-by-day tasks, data rules, evaluation criteria and deliverables. The post-meeting sections below summarise that file and Akshay’s email of 28 November; they were **not decisions made during the 27 November meeting**.

## 1.\. Project objective and scope discussed

-   The modelling work so far has focused on predicting when a bus will reach its next stop using historical bus data from **Curitiba, Brazil**. The wider objective is a passenger-facing journey estimate based on an origin, destination and time requirement.
-   The team discussed an output that could show the route, estimated travel and arrival times, and stages of a journey such as walking to a stop and using public transport. A **Flutter UI** was mentioned as an eventual interface, not something already built.
-   **Decision for the initial proof of concept:** keep the geography limited to the Curitiba data. The group noted that a model trained on Curitiba should not automatically be assumed to work in India, where road conditions and other factors may differ.

## 2.\. Dataset and completed preparation

-   The historical dataset has three main parts: **Bus Itineraries, Bus Lines and Bus Tracking**. The team explained that its files are organised by year, month and date, with daily data stored in parquet files.
-   The earlier file layout was difficult to compile by date. The team re-collected and organised the data, then compiled a single parquet file reported in the meeting as roughly **15–16 GB**. That did not mean the full file had been used for model training.
-   Bus Tracking includes identifiers such as vehicle, route and itinerary, along with timestamps and stop sequence. Bus Itineraries provides stop details, including **latitude and longitude**. Bus Lines provides route details and payment-related information, including whether a service is card-only.
-   The team had prepared additional features including travel time, trip ID, segment ID, dwell time and peak-hour indicators. Its analysis identified roughly **7:00–9:30 AM** as a morning rush period.
-   In the dwell-time prototype, a bus within a **30-metre stop zone**—15 metres before and 15 metres after a stop—was treated as dwelling. The team also discussed cash versus contactless payment as a possible factor affecting dwell time.

## 3.\. Modelling progress and reported results

-   The team had run **classical machine-learning baseline models**, mainly to compare performance with methods described in research papers. This was not yet a complete passenger journey-planning system.
-   On a **2020 sample**, the team reported a difference of about **7–8 seconds** in a comparison with and without dwell-time information. It had **not run that comparison on the complete dataset**. The meeting did not establish a final full-trip result for the proposed system.
-   The team said a large share of its time had gone into data preparation. It had also explored regional data from India but had not found data it could use properly for this work.

## 4.\. Proposed architecture — not yet implemented

-   The team presented a larger graph-based architecture developed using research papers, project requirements and guidance from **Sukhjit Sir**. The proposal included user inputs, a route resolver, recent-bus signals, graph construction, time-based features, predictions for individual segments and a whole-journey estimate.
-   Transformer and graph-neural-network components were part of this **proposed** design. The team said Sukhjit Sir had reviewed the architecture and offered guidance on representing roads, their connections and features. Further resources or papers were expected from him.
-   The team had explored a sample graph representation, but **had not implemented or tested a GCN/GNN model**. It said it still needed to understand the available graph approaches and decide which one was appropriate.

## 5.\. Questions and concerns raised

-   Akshay asked the team to define the system’s **inputs and outputs before settling on a model**. Origin, destination and a time requirement were discussed as inputs. The wording of “time” and “duration” in the architecture needed clarification.
-   He questioned whether the full architecture could realistically be built in the remaining time. The team had prepared data and compared baseline models, but had **not yet built an algorithm that plans a complete passenger journey**.
-   The team confirmed that latitude and longitude are available in the dataset. The discussion made clear, however, that having coordinates is different from proving that a model will generalise to another geography.

## 6.\. Direction agreed during the meeting

-   **Agreed direction:** prioritise a **limited, working proof of concept** rather than trying to implement every part of the larger architecture immediately.
-   **Akshay’s proposal, not a final implementation decision:** he would review the architecture PDF and try to reduce it to a plan achievable in roughly **15–20 days**. He also discussed looking for a simpler way to represent the existing data and its features.
-   The team was asked to share the **architecture PDF** and **dataset markdown/documentation** with Akshay. Email was discussed for sharing the documents; WhatsApp was also mentioned.
-   A follow-up discussion was **proposed** for **28 November**, with the team available after **10:00 AM**. Akshay said he would likely send an invite after preparing the plan. The meeting did not confirm that the call had been scheduled.

## 7.\. Post-meeting: mentor’s 15-day prototype plan

The detailed plan is in **`INTERN 15 DAY PROTOTYPE PLAN.md` in the progress folder**. It turns the meeting’s broad direction into a smaller proposed build. **Use the Markdown file for the complete instructions; the points below are a summary.**

### Proposed prototype

-   Start with **bus line `020` only**. The user supplies a boarding stop, a later stop on the same line and direction, and a departure time.
-   The tool returns the stops in order, predicted **full-trip time**, a low–high range of about **P10–P90**, the simple historical-average estimate, and predicted arrival time.
-   A **command-line tool is enough**; a Streamlit page is optional. The full-city digital twin, transfers between lines and the PDF’s GraphSAGE/GRU/Transformer model are **outside this 15-day prototype**.
-   The model must be compared against a **simple historical average**. The key test is whether it improves **full-trip error**, not just one-hop predictions.

### Data and evaluation rules

-   Do not load the complete master parquet into laptop memory. The plan describes it as approximately **14.7 GB and 525 million rows**. Read only the required columns, one day or row group at a time.
-   Create a small subset for line `020` using a few weeks from **2018 or 2019**, subject to checking available dates and whether the stored line code is `"020"` or `"20"`. Aim for a file that opens quickly, ideally under about **500 MB**.
-   Each row represents **one stop-to-stop hop**. Build a passenger trip by joining consecutive hops on the same `trip_id`.
-   Split data by **`service_date`**: older dates for training, middle dates for validation and newest dates for testing. Do not shuffle rows or use test dates to calculate historical averages.
-   Predict `travel_time_sec`. Do **not** train on `speed_kmh`, `net_moving_sec` or `congestion_index`, because those fields are derived from the true travel time. Do not feed `arrival_time` into the model or use a future bus as the “bus ahead.”
-   Remove duplicate crossings and examine implausible travel times. Plot dwell time first; do not build a separate dwell model unless the subset shows that it is useful.
-   Report errors for **both one hop and a full trip**. The plan makes full-trip **MAE** the main comparison against the baseline.

### Proposed day-by-day sequence

| Period | Proposed work | Expected checkpoint |
| --- | --- | --- |
| **Days 1–2** | Make the small line-`020` dataset; check dates, columns and data quality; document allowed and forbidden columns. | A file that opens quickly and a travel-time-by-hour plot. |
| **Days 3–4** | Clean hops, split by date and build a historical average using **training dates only**. | Baseline validation MAE before training LightGBM. |
| **Days 5–7** | Train LightGBM for hop time and low/high estimates; assemble full trips; compare hop and trip errors with the average. | Check whether the model beats the baseline, especially for full trips. |
| **Days 8–10** | Test previous-stop time, a previously passed bus on the same segment, and moving the clock forward along the predicted trip. | A table showing which signals actually helped. |
| **Days 11–13** | Build a runnable stop-to-stop query and demo; check the low–high range against real trips. | Someone else can run the demo on a date not used for training. |
| **Days 14–15** | Prepare results, three failure cases, a short write-up and README. | A reproducible hand-in with data paths, comparisons and limitations. |

The file proposes work for **“Intern A”** on data, splits, baseline and evaluation, and **“Intern B”** on modelling and the demo. It does **not** assign those roles to named people. It also says that if time runs short, the team should **simplify the model rather than drop the demo or error table**.

## 8\. Post-meeting: Akshay’s email of 28 November

-   Akshay sent the proposed plan to **Nishant and Vishal** for review. He described it as a **broad direction rather than a rigid schedule**, with a working prototype as the objective for the next **15 days**.
-   He asked them to check the plan against the project’s core objectives and **Sukhjit Sir’s problem statement**, flag anything that did not align, and ask questions where needed.
-   He also requested **Sukhjit Sir’s input and go-ahead** on this specific plan, and offered to discuss it the following day if required. The email **does not confirm that this review or approval had happened**.

## Action items

| Task | Owner | Deadline |
| --- | --- | --- |
| Share the architecture PDF and dataset markdown/documentation with Akshay. | Team; individual sender not firmly specified | Not specified |
| Review the architecture and prepare a smaller prototype plan. | Akshay Kumar | If possible, by 28 November 2026 |
| Review the shared 15-day plan against the project objectives and flag any misalignment. | Nishant and Vishal | Not specified |
| Get Sukhjit Sir’s input and go-ahead on the 15-day plan. | Nishant and Vishal, as requested in Akshay’s email | Not specified |
| Discuss the plan if clarification is needed. | Akshay, Nishant and Vishal | Offered for 29 November 2026; time not specified |
| Build and demonstrate the proposed line-`020` prototype, subject to review of the plan. | Named individual owners not specified; the plan proposes an Intern A/Intern B split | Target: within 15 working days; exact hand-in date not specified |