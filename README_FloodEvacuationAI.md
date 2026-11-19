# FloodEvacuationAI

### AI-Based Early Flood Risk Prediction and Risk-Aware Dynamic Evacuation Planning Using Multi-Temporal Satellite Imagery and Machine Learning

FloodEvacuationAI is an experimental geospatial decision-support
prototype focused on the Vijayawada region of Andhra Pradesh, India. It
combines land-cover classification, satellite-derived candidate
flood-mask analysis, an integrated heuristic flood-risk layer, and
graph-based evacuation route comparison in an interactive Streamlit
dashboard.

> **Important:** This is a research prototype. Its flood-risk layer is
> heuristic, its flood mask represents candidate inundation rather than
> verified ground truth, and its evacuation routes are not guaranteed to
> be safe. It is not an operational emergency warning or navigation
> system.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Objectives](#objectives)
-   [System Workflow](#system-workflow)
-   [Main Modules](#main-modules)
-   [Technology Stack](#technology-stack)
-   [Evaluation Results](#evaluation-results)
-   [Project Structure](#project-structure)
-   [Installation](#installation)
-   [Running the Dashboard](#running-the-dashboard)
-   [Limitations](#limitations)
-   [Future Improvements](#future-improvements)
-   [Disclaimer](#disclaimer)

## Project Overview

Flooding can affect residential areas, roads, agricultural land, and
essential infrastructure. Decisions during flood events require
information about land cover, potential inundation, geographical
conditions, and available road connections.

This project explores how machine learning and geospatial analysis can
be combined to support flood-related decision-making.

### Objectives

-   Classify image inputs into selected land-cover categories.
-   Analyze satellite-derived flood-related surface changes and generate
    candidate flood masks.
-   Combine environmental and geographical factors into an experimental
    relative-risk layer.
-   Represent roads as a graph and calculate alternative routes.
-   Compare route distance with candidate flood-exposure costs.
-   Present outputs through an interactive dashboard.

## System Workflow

``` text
Satellite and Geographical Data
              |
              v
       Data Preprocessing
              |
              v
   MobileNetV2 Land-Cover Model
              |
              v
   Flood-Mask / Surface-Change Analysis
              |
              v
 Experimental Integrated Risk Raster
              |
              v
       Road Network Graph
              |
              v
 Shortest and Flood-Penalized Routing
              |
              v
       Streamlit Dashboard
              |
              v
     Maps, Outputs and Comparisons
```

The modules provide complementary information. Land-cover
classification, candidate flood-mask analysis, heuristic risk scoring,
and route calculation are separate components; their metrics must not be
interpreted as one overall system-accuracy score.

## Main Modules

### 1. Land-Cover Classification

A MobileNetV2-based image classification model classifies inputs into
six categories:

-   Agriculture
-   Barren
-   Roads
-   Urban
-   Vegetation
-   Water

The model uses transfer learning to adapt a pretrained visual feature
extractor to the project's land-cover categories.

### 2. Flood-Mask Analysis

Satellite observations are analyzed for flood-related surface changes.
Thresholding and filtering are used to generate candidate flood masks.

The generated mask is an estimate of candidate inundation. It should not
be treated as confirmed flood extent unless independently verified
against suitable reference data.

### 3. Integrated Flood-Risk Layer

The experimental integrated risk raster combines five factors using the
following configured weights:

  Factor              Weight
  ----------------- --------
  Rainfall               30%
  Land cover             25%
  Water proximity        20%
  Elevation              15%
  Drainage               10%

Conceptually:

`R = 0.30R_r + 0.25R_l + 0.20R_w + 0.15R_e + 0.10R_d`

where each term represents the corresponding factor score. These weights
form an experimental heuristic configuration. The resulting raster is a
relative risk indicator, not a calibrated probability of flooding.

### 4. Road-Network and Evacuation Routing

The road network is represented as a graph:

-   Nodes represent road connection points or intersections.
-   Edges represent road segments.
-   Edge attributes can represent distance and candidate flood exposure.

The system compares a shortest-distance route with a flood-penalized
alternative. The penalty discourages paths that intersect areas marked
as candidate flood exposure.

A conceptual route cost is:

`C = D + λF`

where `D` is road distance, `F` is candidate flood exposure, and `λ` is
the flood-penalty factor. This is a conceptual description; check the
implementation for the exact cost calculation and units.

### 5. Streamlit Dashboard

The dashboard brings the project modules together and supports
interactive exploration of available outputs, including image
classification, map layers, origin and destination selection, route
generation, and route comparison.

## Technology Stack

  Area                          Technology
  ----------------------------- -------------------------------------
  Programming language          Python
  Deep learning                 PyTorch / MobileNetV2
  Geospatial raster data        GeoTIFF and raster-processing tools
  Vector geospatial data        GeoJSON
  Road-network representation   NetworkX
  Dashboard                     Streamlit
  Map visualization             Folium
  Model evaluation              Classification metrics

Refer to the project's dependency file for exact package versions and
complete requirements.

## Evaluation Results

### MobileNetV2 Land-Cover Test Results

The expanded land-cover model was evaluated on **112 test images**
across six categories.

  Metric                     Result
  -------------------- ------------
  Test accuracy          **79.46%**
  Macro precision            79.67%
  Macro recall               79.22%
  Macro F1-score             79.23%
  Weighted precision         80.11%
  Weighted recall            79.46%
  Weighted F1-score          79.59%

#### Class-wise F1-scores

  Class           F1-score
  ------------- ----------
  Agriculture       80.85%
  Barren            75.86%
  Roads             74.42%
  Urban             75.68%
  Vegetation        90.00%
  Water             78.57%

Vegetation achieved the highest class-wise F1-score in this evaluation.
Roads had the lowest class-wise F1-score among the six categories. These
results describe the land-cover model's performance on the reported test
set; they do not measure flood-detection or flood-risk accuracy.

### Flood-Mask Evaluation

A filtered-versus-raw flood-mask comparison was reported at a **−2 dB
threshold**.

  Metric             Filtered result
  ---------------- -----------------
  Accuracy                    86.64%
  Precision                   34.20%
  Recall                      39.24%
  F1-score                    36.55%
  IoU                         22.36%
  Candidate area          168.37 km²

Pixel accuracy can be affected by class imbalance, particularly when
non-flood pixels greatly outnumber flood pixels. F1-score and
Intersection over Union (IoU) provide additional information about
overlap between the candidate mask and reference mask.

The provenance, quality, alignment, and independence of the reference
mask must be established before treating these metrics as evidence of
real-world flood-detection performance.

### Evacuation Route Demonstration

One route demonstration produced the following results:

  Metric                            Shortest-distance route   Flood-penalized route
  ------------------------------- ------------------------- -----------------------
  Distance                                        0.6904 km               0.7239 km
  Candidate exposure equivalent                   0.2634 km               0.0224 km
  Unknown exposure equivalent                     0.0000 km               0.0000 km

For this demonstration:

-   Route distance increased by approximately **4.85%**.
-   Candidate flood-exposure equivalent decreased by approximately
    **91.50%**.

These values describe one experimental route comparison. Candidate
exposure is derived from the candidate flood mask; it is not confirmed
road inundation or a measured reduction in real-world danger. Other
origin-destination pairs may produce different results.

### Functional Testing

Twelve manually executed functional test cases were reported as passing.

  Test area                   Expected behaviour
  --------------------------- ------------------------------------
  Application launch          Dashboard loads
  Image input                 Input image loads
  Land-cover classification   Model generates a prediction
  Classification output       Results are displayed
  Risk map                    Risk layer loads
  Map controls                Available layers can be toggled
  Origin selection            Origin can be selected
  Destination selection       Destination can be selected
  Shortest route              Route is generated
  Flood-penalized route       Alternative route is generated
  Route comparison            Route alternatives can be compared
  Invalid input               Invalid input is handled

**Reported result: 12/12 passed (100% pass rate).**

This is a functional test pass rate for the listed test cases. It is not
an AI accuracy score or a guarantee of operational reliability. System
performance measurements and independent flood-risk validation remain
pending.

## Project Structure

The following is a high-level guide to known directories. Inspect the
repository for the complete and current file tree.

``` text
FloodEvacuationAI/
|
├── app.py
├── models/
│   └── inference/
│       └── evaluate_expanded_model.py
├── dataset/
│   └── temporal/
│       └── krishna_flood_2024/
│           └── flood_analysis/
├── outputs/
│   ├── evaluation/
│   ├── flood_risk/
│   └── evacuation/
└── README.md
```

Examples of generated outputs include:

-   `outputs/flood_risk/experimental_integrated_risk.tif`
-   `outputs/evacuation/candidate_evacuation_routes.geojson`
-   `outputs/evacuation/flood_aware_routes.geojson`
-   `outputs/evacuation/route_demo_report.txt`
-   `outputs/evaluation/expanded_model_test_report.txt`

Large datasets, model weights, and generated rasters may be excluded
from GitHub depending on repository size and licensing constraints.

## Installation

### 1. Clone the repository

``` bash
git clone https://github.com/Grandhisrikar2005/FloodEvacuationAI.git
cd FloodEvacuationAI
```

### 2. Create a virtual environment

Windows PowerShell:

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

``` cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

macOS / Linux:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the repository contains a `requirements.txt` file:

``` bash
pip install -r requirements.txt
```

If no dependency file is present, install the packages specified by the
project's imports and setup instructions. Geospatial packages can have
platform-specific installation requirements.

## Running the Dashboard

From the project root:

``` bash
streamlit run app.py
```

Streamlit normally prints a local address in the terminal. Open that
address in a browser to access the dashboard.

If the application requires datasets, model weights, or configuration
files, make sure they are present at the paths expected by the code.

### Running land-cover evaluation

``` bash
python models/inference/evaluate_expanded_model.py
```

The reported evaluation output was saved to:

``` text
outputs/evaluation/expanded_model_test_report.txt
```

## Limitations

1.  **Land-cover classification:** The reported test accuracy is 79.46%;
    predictions are not error-free.
2.  **Flood-mask uncertainty:** Candidate flood masks may contain false
    positives and false negatives and should be checked against
    independent reference information.
3.  **Heuristic risk model:** Integrated risk weights are experimental
    and have not been independently calibrated as flood probabilities.
4.  **Reference-data dependence:** Flood-mask evaluation metrics depend
    on the quality, provenance, alignment, and independence of the
    reference mask.
5.  **Routing assumptions:** Route penalties are based on candidate
    flood exposure, not verified road water depth or live road
    conditions.
6.  **Real-time information:** The prototype does not guarantee access
    to live flood levels, road closures, traffic, or emergency-service
    availability.
7.  **Validation still required:** System performance benchmarking and
    independent flood-risk validation remain pending.

## Future Improvements

-   Validate flood masks against independent, authoritative flood-extent
    datasets.
-   Calibrate and evaluate the integrated risk model using historical
    observations.
-   Incorporate additional rainfall, river-level, terrain,
    soil-moisture, and drainage data.
-   Improve land-cover training data and class-wise performance.
-   Benchmark model inference, risk-layer processing, route calculation,
    and dashboard startup.
-   Integrate verified real-time flood and road-closure information
    where available.
-   Add emergency shelters, hospitals, and relief-centre information.
-   Conduct field-based testing and obtain feedback from relevant domain
    experts.

## Disclaimer

FloodEvacuationAI is an academic and experimental prototype intended for
research, demonstration, and educational purposes. It must not be used
as the sole basis for emergency evacuation decisions. Candidate flood
masks, heuristic risk scores, and computed routes may be inaccurate or
incomplete. Always follow official emergency alerts, local authorities,
and verified evacuation instructions.
